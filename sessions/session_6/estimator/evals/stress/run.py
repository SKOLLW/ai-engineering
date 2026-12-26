"""Stress-test runner: play the scripted conversations and write one CSV row per turn.

Without --http the app runs in-process (TestClient, isolated session store).
Each successful turn is also saved to <output stem>.raw.jsonl, so results can be
recomputed without paying for the calls again.

    uv run python -m evals.stress.run --http http://localhost:8000 --repeats 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import mean
from typing import Any, TextIO

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import get_session_store
from app.main import app
from app.sessions.store import SessionStore
from evals.stress.fixtures.build_pdfs import ATTACHMENT_FACT, SIZES_KB, build_pdf
from evals.stress.metrics import CostBudgetMetric, LatencyBudgetMetric, MemoryDriftMetric
from evals.stress.scenarios import PROJECT_TYPE, SCENARIOS, Scenario, Turn

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
HTTP_TIMEOUT_S = 600.0
MAX_CONSECUTIVE_FAILURES = 5
MAX_TURNS = 20

OBSERVATION_FIELDS = (
    "turn_index",
    "session_id",
    "enriched_transcript_chars",
    "attachments_total_chars",
    "messages_in_window",
    "anchors_count",
    "summary_chars",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "latency_ms",
    "cache_hit_kind",
    "last_resolved_tier",
)
DRIFT_FACTS = {
    "drift_nimbus": "Nimbus",
    "drift_react": "React",
    "drift_flutter": "Flutter",
    "drift_30000": "30,000",
    "drift_80000": "80,000",
}
COLUMNS = (
    "scenario",
    "attachment_kb",
    "repeat",
    "turn",
    "status",
    "error",
    *OBSERVATION_FIELDS,
    "latency_budget",
    "cost_budget",
    "memory_drift",
    *DRIFT_FACTS,
    "attachment_recall",
)


class TurnFailed(Exception):
    """An HTTP error status, or (``transport=True``) no usable connection."""

    def __init__(self, message: str, *, transport: bool) -> None:
        super().__init__(message)
        self.transport = transport


class RunAborted(Exception):
    """Too many failed turns in a row."""


class Recorder:
    """Writes each row at once, keeps the tally and stops a run that only fails."""

    def __init__(self, csv_file: TextIO, raw_file: TextIO, *, write_header: bool) -> None:
        self._csv_file = csv_file
        self._raw_file = raw_file
        self._writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
        self.counts = {"ok": 0, "error": 0, "skipped": 0}
        self.cost_usd = 0.0
        self.unknown_costs = 0
        self._failures_in_a_row = 0
        if write_header:
            self._writer.writeheader()
            csv_file.flush()

    def ok(self, row: dict, raw: dict) -> None:
        self._raw_file.write(json.dumps(raw) + "\n")
        self._raw_file.flush()
        self._failures_in_a_row = 0
        if row["cost_usd"] is None:
            self.unknown_costs += 1
        else:
            self.cost_usd += row["cost_usd"]
        self._write(row)

    def error(self, row: dict) -> None:
        self._write(row)
        self._failures_in_a_row += 1
        if self._failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
            raise RunAborted(
                f"Stopped: {MAX_CONSECUTIVE_FAILURES} consecutive failed turns. "
                f"Last error: {row['error']}. Check the server and the API key."
            )

    def skipped(self, row: dict) -> None:
        self._write(row)

    def _write(self, row: dict) -> None:
        self._writer.writerow(row)
        self._csv_file.flush()
        self.counts[row["status"]] += 1
        print(_progress_line(row), flush=True)


def _progress_line(row: dict) -> str:
    line = (
        f"{row['scenario']} {row['attachment_kb']}kb repeat={row['repeat']} "
        f"turn={row['turn']} {row['status']}"
    )
    if row["status"] == "ok":
        line += f" latency_ms={row['latency_ms']} cost_usd={row['cost_usd']}"
    elif row["status"] == "error":
        line += f" ({row['error']})"
    return line


def _short(text: str) -> str:
    """One ASCII line, short enough for a CSV cell and the console."""
    return " ".join(text.split()).encode("ascii", "replace").decode()[:200]


def _call(client: Any, method: str, url: str, **kwargs: Any) -> dict:
    try:
        response = client.request(method, url, **kwargs)
    except httpx.HTTPError as exc:
        raise TurnFailed(_short(f"{type(exc).__name__} {exc}"), transport=True) from exc
    if not response.is_success:
        try:
            detail = str(response.json()["detail"])
        except (ValueError, KeyError, TypeError):  # not the FastAPI error shape
            detail = response.text
        raise TurnFailed(_short(f"{response.status_code} {detail}"), transport=False)
    return response.json()


def _play_turn(
    client: Any, session_id: str, turn: Turn, pdf: tuple[str, bytes] | None
) -> tuple[str, dict]:
    """Send one turn. Returns the estimate summary and the session snapshot."""
    request: dict[str, Any] = {
        "data": {
            "transcript": turn.transcript,
            "project_type": PROJECT_TYPE,
            "detail_level": "medium",
            "output_format": "phases_table",
        }
    }
    if pdf is not None:
        request["files"] = [("attachments", (*pdf, "application/pdf"))]
    payload = _call(client, "POST", f"/sessions/{session_id}/estimate", **request)
    snapshot = _call(client, "GET", f"/sessions/{session_id}")
    return payload["result"]["summary"], snapshot


def _memory_columns(scenario: Scenario, turn_index: int, snapshot: dict) -> dict:
    declared = {
        turn.fact_to_remember
        for turn in scenario.first(turn_index - 1)
        if turn.fact_to_remember is not None
    }

    def score(fact: str) -> float:
        return MemoryDriftMetric(fact).evaluate(snapshot).score

    columns: dict[str, Any] = {
        column: int(score(fact)) for column, fact in DRIFT_FACTS.items() if fact in declared
    }
    still_true = [
        fact for fact in sorted(declared) if turn_index < scenario.superseded.get(fact, math.inf)
    ]
    if still_true:
        columns["memory_drift"] = round(mean(score(fact) for fact in still_true), 4)
    return columns


def _ok_columns(
    args: argparse.Namespace,
    scenario: Scenario,
    size_kb: int,
    turn: Turn,
    summary: str,
    snapshot: dict,
) -> dict:
    observed = snapshot["last_turn_observed"]
    latency = LatencyBudgetMetric(args.latency_budget_ms).evaluate(observed)
    cost = CostBudgetMetric(args.cost_budget_usd).evaluate(observed)
    row = {field: observed[field] for field in OBSERVATION_FIELDS}
    row |= {"latency_budget": int(latency.passed), "cost_budget": int(cost.passed)}
    row |= _memory_columns(scenario, turn.turn_index, snapshot)
    if size_kb:
        row["attachment_recall"] = int(ATTACHMENT_FACT.casefold() in summary.casefold())
    return row


def _run_session(
    client: Any,
    recorder: Recorder,
    args: argparse.Namespace,
    scenario: Scenario,
    size_kb: int,
    repeat: int,
    pdf: tuple[str, bytes] | None,
) -> None:
    key = {"scenario": scenario.name, "attachment_kb": size_kb, "repeat": repeat}

    def fail(turn: Turn, exc: TurnFailed) -> None:
        recorder.error(
            key
            | {"turn": turn.turn_index, "status": "error", "error": str(exc)}
            | {"latency_budget": 0, "cost_budget": 0}
        )

    def skip(turns: tuple[Turn, ...]) -> None:
        for turn in turns:
            recorder.skipped(key | {"turn": turn.turn_index, "status": "skipped"})

    turns = scenario.first(args.turns)
    try:
        session_id = _call(client, "POST", "/sessions")["session_id"]
    except TurnFailed as exc:
        # Without a session no turn of this conversation can run.
        fail(turns[0], exc)
        skip(turns[1:])
        return

    for position, turn in enumerate(turns):
        try:
            summary, snapshot = _play_turn(client, session_id, turn, None if position else pdf)
        except TurnFailed as exc:
            fail(turn, exc)
            if exc.transport:
                # The server may or may not have stored the turn: the session is unusable.
                skip(turns[position + 1 :])
                return
            continue
        turn_key = key | {"turn": turn.turn_index}
        columns = _ok_columns(args, scenario, size_kb, turn, summary, snapshot)
        recorder.ok(
            turn_key | {"status": "ok"} | columns,
            turn_key | {"result_summary": summary, "snapshot": snapshot},
        )


def _build_pdfs(sizes: list[int]) -> dict[int, tuple[str, bytes]]:
    pdfs = {}
    for size_kb in sizes:
        if size_kb:
            path = build_pdf(size_kb, FIXTURES_DIR)
            pdfs[size_kb] = (path.name, path.read_bytes())
    return pdfs


@contextmanager
def _open_client(base_url: str | None) -> Iterator[Any]:
    if base_url:
        with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_S) as client:
            yield client
        return
    # One store for the whole run, apart from any the dev server may use.
    store = SessionStore(max_turns=get_settings().MAX_CONVERSATION_TURNS)
    app.dependency_overrides[get_session_store] = lambda: store
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_session_store, None)


def _comma_list(item: Callable[[str], Any]) -> Callable[[str], list]:
    def parse(text: str) -> list:
        return [item(part.strip()) for part in text.split(",")]

    return parse


def _scenario_name(text: str) -> str:
    if text not in SCENARIOS:
        raise argparse.ArgumentTypeError(
            f"unknown scenario {text!r}; choose from {', '.join(SCENARIOS)}"
        )
    return text


def _number(kind: type, minimum: float, maximum: float = math.inf) -> Callable[[str], int | float]:
    def parse(text: str) -> int | float:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a valid number: {text!r}") from None
        if not (math.isfinite(value) and minimum <= value <= maximum):
            raise argparse.ArgumentTypeError(f"{text!r} is out of range")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.stress.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--http", help="base URL of a running server (absent: in-process)")
    parser.add_argument(
        "--scenarios",
        type=_comma_list(_scenario_name),
        default=",".join(SCENARIOS),
        help="comma list (default: %(default)s)",
    )
    parser.add_argument(
        "--attachment-sizes",
        type=_comma_list(_number(int, 0)),
        default=",".join(str(size) for size in (0, *SIZES_KB)),
        help="comma list, KB of extracted text; 0 = no file (default: %(default)s)",
    )
    parser.add_argument("--repeats", type=_number(int, 1), default=3, help="default: %(default)s")
    parser.add_argument(
        "--turns",
        type=_number(int, 1, MAX_TURNS),
        default=MAX_TURNS,
        help="first N turns of each scenario, 1..20 (default: %(default)s)",
    )
    parser.add_argument(
        "--latency-budget-ms", type=_number(int, 0), default=4000, help="default: %(default)s"
    )
    parser.add_argument(
        "--cost-budget-usd", type=_number(float, 0), default=0.002, help="default: %(default)s"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/stress/results.csv"),
        help="CSV file, overwritten unless --append (default: evals/stress/results.csv)",
    )
    parser.add_argument("--append", action="store_true", help="add rows to an existing CSV")
    return parser


def _existing_header(path: Path) -> list[str] | None:
    """The first CSV line, or ``None`` when the file is missing or empty."""
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle), None)


def main(argv: list[str] | None = None, client: Any | None = None) -> int:
    """``client`` is anything with ``request(method, url, **kwargs)``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    header = _existing_header(args.output) if args.append else None
    if header is not None and header != list(COLUMNS):
        parser.error(f"cannot append: the header of {args.output} is different")

    pdfs = _build_pdfs(args.attachment_sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    started = time.perf_counter()
    exit_code = 0
    with (
        args.output.open(mode, newline="", encoding="utf-8") as csv_file,
        args.output.with_suffix(".raw.jsonl").open(mode, encoding="utf-8") as raw_file,
        _open_client(args.http) if client is None else nullcontext(client) as active,
    ):
        recorder = Recorder(csv_file, raw_file, write_header=header is None)
        try:
            for name in args.scenarios:
                for size_kb in args.attachment_sizes:
                    for repeat in range(1, args.repeats + 1):
                        _run_session(
                            active,
                            recorder,
                            args,
                            SCENARIOS[name],
                            size_kb,
                            repeat,
                            pdfs.get(size_kb),
                        )
        except RunAborted as exc:
            print(exc)
            exit_code = 1

    counts = recorder.counts
    unknown = f" (+{recorder.unknown_costs} turns with unknown cost)"
    print(
        f"Turns ok={counts['ok']} failed={counts['error']} skipped={counts['skipped']}; "
        f"main-call cost USD {recorder.cost_usd:.6f}"
        f"{unknown if recorder.unknown_costs else ''}; "
        f"elapsed {time.perf_counter() - started:.1f} s"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
