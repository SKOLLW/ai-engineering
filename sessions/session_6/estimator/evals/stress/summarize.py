"""Print the Markdown tables of the stress report from the results CSV.

uv run python -m evals.stress.summarize [--input evals/stress/results.csv]
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

from evals.stress.scenarios import SCENARIOS, TURN_CHECKPOINTS

DEFAULT_INPUT = Path("evals/stress/results.csv")
# Lower edge of each tokens_in bucket. The last bucket has no upper edge.
TOKEN_BUCKETS = (0, 3000, 4000, 5000, 6000, 12000)
DRIFT_TURNS = (2, 3, 6, 8, 10, 12, 15, 20)
COST_TURNS = (1, 7, 20)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], p: int) -> float:
    """Nearest rank: the value at position ceil(p/100 * n) of the sorted list."""
    return sorted(values)[math.ceil(p * len(values) / 100) - 1]


def _ok(rows: Iterable[dict]) -> list[dict]:
    return [r for r in rows if r["status"] == "ok"]


def _numbers(rows: Iterable[dict], column: str) -> list[float]:
    """The non-blank cells of one column."""
    return [float(r[column]) for r in rows if r[column] != ""]


def _latency(rows: list[dict], p: int) -> str:
    values = _numbers(rows, "latency_ms")
    return f"{percentile(values, p):.0f}" if values else "n/a"


def _mean(rows: list[dict], column: str) -> str:
    values = _numbers(rows, column)
    return f"{mean(values):.3f}" if values else "n/a"


def _table(header: list[str], lines: list[list[str]]) -> str:
    rows = [header, ["---"] * len(header), *lines]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in rows)


def _status_section(rows: list[dict]) -> str:
    counts = Counter(r["status"] for r in rows)
    text = (
        f"Rows: {len(rows)} (ok {counts['ok']}, error {counts['error']}, "
        f"skipped {counts['skipped']}). The tables use ok rows only."
    )
    for r in rows:
        if r["status"] != "ok":
            text += (
                f"\n- {r['status']}: {r['scenario']} {r['attachment_kb']} KB "
                f"repeat {r['repeat']} turn {r['turn']} {r['error']}".rstrip()
            )
    return text


def _summary_table(rows: list[dict]) -> str:
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["scenario"], int(r["attachment_kb"])), []).append(r)

    lines = []
    for (scenario, size_kb), group in groups.items():
        ok = _ok(group)
        costs = _numbers(ok, "cost_usd")
        unknown = len(ok) - len(costs)
        cost = f"{sum(costs):.6f}" + (f" ({unknown} unknown)" if unknown else "")
        hits = Counter(r["cache_hit_kind"] for r in ok)
        rates = [f"{hits[kind] / len(ok):.0%}" if ok else "n/a" for kind in ("exact", "semantic")]
        recall = _numbers(ok, "attachment_recall")
        lines.append(
            [
                scenario,
                str(size_kb),
                str(len(ok)),
                str(len(group) - len(ok)),
                _latency(ok, 50),
                _latency(ok, 95),
                cost,
                *rates,
                _mean(ok, "memory_drift"),
                f"{sum(recall):.0f}/{len(recall)}" if size_kb and recall else "n/a",
            ]
        )
    header = [
        "scenario", "attachment KB", "turns (n)", "not ok", "P50 latency ms",
        "P95 latency ms", "total cost USD", "exact hit rate", "semantic hit rate",
        "mean memory_drift", "attachment_recall",
    ]  # fmt: skip
    return _table(header, lines)


def _latency_table(rows: list[dict]) -> str:
    ok = _ok(rows)
    lines = []
    for low, high in zip(TOKEN_BUCKETS, (*TOKEN_BUCKETS[1:], math.inf)):
        bucket = [r for r in ok if r["tokens_in"] and low <= float(r["tokens_in"]) < high]
        if low == 0:
            label = f"under {high:,}"
        elif high == math.inf:
            label = f"{low:,} and more"
        else:
            label = f"{low:,}-{high - 1:,}"
        lines.append([label, str(len(bucket)), _latency(bucket, 50), _latency(bucket, 95)])
    return _table(["tokens_in", "turns (n)", "P50 latency ms", "P95 latency ms"], lines)


def _turn_costs(rows: list[dict], scenario: str) -> dict[int, float]:
    """Mean cost of each turn over the sessions without attachment."""
    by_turn: dict[int, list[dict]] = {}
    for r in _ok(rows):
        if r["scenario"] == scenario and int(r["attachment_kb"]) == 0:
            by_turn.setdefault(int(r["turn"]), []).append(r)
    costs = {turn: _numbers(group, "cost_usd") for turn, group in by_turn.items()}
    return {turn: mean(values) for turn, values in costs.items() if values}


def _cost_table(rows: list[dict]) -> str:
    lines = []
    for scenario in SCENARIOS:
        costs = _turn_costs(rows, scenario)
        cells = [scenario]
        for last in TURN_CHECKPOINTS:
            turns = range(1, last + 1)
            complete = all(turn in costs for turn in turns)
            cells.append(f"{sum(costs[t] for t in turns):.6f}" if complete else "n/a")
        cells += [f"{costs[t]:.6f}" if t in costs else "n/a" for t in COST_TURNS]
        ratio = f"{costs[20] / costs[1]:.2f}x" if costs.get(1) and 20 in costs else "n/a"
        lines.append([*cells, ratio])
    header = [
        "scenario",
        *(f"cumulative USD, turn {t}" for t in TURN_CHECKPOINTS),
        *(f"cost of turn {t}" for t in COST_TURNS),
        "turn 20 / turn 1",
    ]
    return _table(header, lines)


def _drift_table(rows: list[dict]) -> str:
    sessions = [r for r in _ok(rows) if int(r["attachment_kb"]) == 0]
    columns = ("memory_drift", "drift_nimbus")
    lines = []
    for turn in DRIFT_TURNS:
        cells = [str(turn)]
        for column in columns:
            for scenario in SCENARIOS:
                at_turn = [
                    r for r in sessions if r["scenario"] == scenario and int(r["turn"]) == turn
                ]
                cells.append(_mean(at_turn, column))
        lines.append(cells)
    header = ["N", *(f"{column} {scenario}" for column in columns for scenario in SCENARIOS)]
    return _table(header, lines)


def render(rows: list[dict]) -> str:
    sections = (
        _status_section(rows),
        "## Summary",
        "Percentile = nearest rank: the value at position ceil(p/100 * n) of the sorted "
        "values. With n=3 the P95 is the maximum.",
        _summary_table(rows),
        "## Curve 1: latency vs tokens_in",
        _latency_table(rows),
        "## Curve 2: cost vs turn (sessions without attachment)",
        _cost_table(rows),
        "## Curve 3: memory_drift vs turn N (sessions without attachment)",
        _drift_table(rows),
    )
    return "\n\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.stress.summarize",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="results CSV (default: %(default)s)"
    )
    print(render(load_rows(parser.parse_args(argv).input)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
