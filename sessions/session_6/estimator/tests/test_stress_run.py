"""The stress-test runner, driven through ``TestClient`` and the fake wrapper."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from app.dependencies import get_session_store
from app.main import app
from app.sessions.models import ProjectMetadata
from evals.stress import run
from evals.stress.scenarios import PROJECT_TYPE, SCENARIOS
from tests.conftest import make_canned_result

HEADER = (
    "scenario,attachment_kb,repeat,turn,status,error,"
    "turn_index,session_id,enriched_transcript_chars,attachments_total_chars,"
    "messages_in_window,anchors_count,summary_chars,tokens_in,tokens_out,cost_usd,"
    "latency_ms,cache_hit_kind,last_resolved_tier,"
    "latency_budget,cost_budget,memory_drift,drift_nimbus,drift_react,drift_flutter,"
    "drift_30000,drift_80000,attachment_recall"
)
OBSERVATION = HEADER.split(",")[6:19]
MEMORY = HEADER.split(",")[21:]


class Spy:
    """Wraps the test client, records each call and can fail chosen estimate calls.

    ``failures`` maps the number of an estimate call (1-based) to an HTTP status
    code or to an exception to raise instead of the real call.
    """

    def __init__(self, client, failures: dict | None = None, on_estimate=None) -> None:
        self.client = client
        self.failures = failures or {}
        self.on_estimate = on_estimate
        self.calls: list[tuple[str, str, dict]] = []
        self.estimates: list[dict] = []

    def request(self, method: str, url: str, **kwargs):
        self.calls.append((method, url, kwargs))
        if url.endswith("/estimate"):
            self.estimates.append(kwargs)
            if self.on_estimate:
                self.on_estimate()
            failure = self.failures.get(len(self.estimates))
            if isinstance(failure, Exception):
                raise failure
            if failure is not None:
                return httpx.Response(failure, json={"detail": "Upstream LLM call failed"})
        return self.client.request(method, url, **kwargs)


@pytest.fixture(autouse=True)
def _fixtures_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(run, "FIXTURES_DIR", tmp_path / "pdfs")


@pytest.fixture
def output(tmp_path: Path) -> Path:
    return tmp_path / "results.csv"


@pytest.fixture
def spy(conversational_client):
    return Spy(conversational_client[0])


def _run(client, output: Path, *extra: str, scenarios="growing", sizes="0", repeats=1, turns=2):
    argv = [
        "--output", str(output),
        "--scenarios", scenarios,
        "--attachment-sizes", sizes,
        "--repeats", str(repeats),
        "--turns", str(turns),
        *extra,
    ]  # fmt: skip
    return run.main(argv, client=client)


def _rows(output: Path) -> list[dict[str, str]]:
    with output.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _raw(output: Path) -> list[dict]:
    text = output.with_suffix(".raw.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_one_row_per_turn_with_the_exact_header(spy, output: Path, capsys) -> None:
    code = _run(spy, output, scenarios="growing,pivot", sizes="0,5", repeats=2, turns=3)

    assert code == 0
    assert output.read_text(encoding="utf-8").splitlines()[0] == HEADER
    rows = _rows(output)
    assert [(r["scenario"], r["attachment_kb"], r["repeat"], r["turn"]) for r in rows] == [
        (s, kb, str(n), str(t))
        for s in ("growing", "pivot")
        for kb in ("0", "5")
        for n in (1, 2)
        for t in (1, 2, 3)
    ]
    assert {r["status"] for r in rows} == {"ok"}
    assert [r["turn_index"] for r in rows[:6]] == ["1", "2", "3", "1", "2", "3"]
    assert len({r["session_id"] for r in rows}) == 8
    assert all(r["latency_budget"] == "1" and r["cost_budget"] == "0" for r in rows)

    printed = capsys.readouterr().out
    assert printed.isascii()
    assert "ok=24 failed=0 skipped=0" in printed


def test_form_fields_and_budgets(spy, output: Path, fake_wrapper) -> None:
    fake_chat = fake_wrapper.complete_structured_chat

    def priced(**kwargs):
        result, meta = fake_chat(**kwargs)
        return result, {**meta, "cost_usd": 0.001, "latency_ms": 100}

    fake_wrapper.complete_structured_chat = priced
    _run(spy, output, "--latency-budget-ms", "99", "--cost-budget-usd", "0.001", turns=1)

    assert spy.estimates[0]["data"] == {
        "transcript": SCENARIOS["growing"].turns[0].transcript,
        "project_type": PROJECT_TYPE,
        "detail_level": "medium",
        "output_format": "phases_table",
    }
    (row,) = _rows(output)
    assert (row["latency_budget"], row["cost_budget"]) == ("0", "1")


def test_pdf_goes_with_turn_one_only(spy, output: Path) -> None:
    _run(spy, output, sizes="0,5", turns=2)

    files = [kwargs.get("files") for kwargs in spy.estimates]
    assert [bool(f) for f in files] == [False, False, True, False]
    ((field, (name, content, mime)),) = files[2]
    assert (field, name, mime) == ("attachments", "attach_5kb.pdf", "application/pdf")
    assert content.startswith(b"%PDF")
    chars = [int(r["attachments_total_chars"]) for r in _rows(output)]
    assert chars[2] > 4000
    assert [chars[0], chars[1], chars[3]] == [0, 0, 0]


def test_no_pdf_is_built_for_size_zero(spy, output: Path) -> None:
    _run(spy, output, sizes="0", turns=1)

    assert not run.FIXTURES_DIR.exists()


def test_drift_columns_and_superseded_facts(spy, output: Path, fake_wrapper) -> None:
    stored = [
        ProjectMetadata(project_name="Nimbus"),
        ProjectMetadata(mentioned_technologies=["React"]),
        ProjectMetadata(),
        ProjectMetadata(),
        ProjectMetadata(mentioned_technologies=["Flutter"]),
        ProjectMetadata(),
    ]
    for metadata in stored:
        fake_wrapper.add_turn(metadata=metadata)

    _run(spy, output, scenarios="pivot", turns=6)

    columns = ("memory_drift", "drift_nimbus", "drift_react", "drift_flutter")
    assert [tuple(r[c] for c in columns) for r in _rows(output)] == [
        ("", "", "", ""),
        ("1.0", "1", "", ""),
        ("1.0", "1", "1", ""),
        ("0.6667", "1", "1", ""),
        ("0.3333", "1", "1", ""),  # React is superseded from turn 5 on
        ("0.5", "1", "1", "1"),
    ]
    assert {(r["drift_30000"], r["drift_80000"]) for r in _rows(output)} == {("", "")}


def test_a_forgotten_fact_is_zero(spy, output: Path) -> None:
    _run(spy, output, scenarios="contradiction", turns=4)

    last = _rows(output)[-1]
    assert (last["drift_30000"], last["drift_80000"]) == ("0", "")
    assert last["memory_drift"] == "0.0"


def test_attachment_recall(spy, output: Path, fake_wrapper) -> None:
    recalled = make_canned_result()
    recalled.summary = "CRM build that talks to the QUILLMARK ledger."
    for result in (recalled, recalled, recalled, make_canned_result()):
        fake_wrapper.add_turn(result=result)

    _run(spy, output, sizes="0,5", turns=2)

    assert [r["attachment_recall"] for r in _rows(output)] == ["", "", "1", "0"]


def test_http_error_gives_an_error_row_and_the_run_goes_on(
    conversational_client, output: Path
) -> None:
    spy = Spy(conversational_client[0], failures={2: 502})

    assert _run(spy, output, turns=3) == 0

    rows = _rows(output)
    assert [r["status"] for r in rows] == ["ok", "error", "ok"]
    failed = rows[1]
    assert failed["error"] == "502 Upstream LLM call failed"
    assert all(failed[c] == "" for c in OBSERVATION + MEMORY)
    assert (failed["latency_budget"], failed["cost_budget"]) == ("0", "0")
    assert (rows[2]["turn"], rows[2]["turn_index"]) == ("3", "2")
    assert [r["turn"] for r in _raw(output)] == [1, 3]


def test_transport_error_skips_the_rest_of_the_session(conversational_client, output: Path) -> None:
    spy = Spy(conversational_client[0], failures={2: httpx.ReadTimeout("timed out")})

    assert _run(spy, output, repeats=2, turns=4) == 0

    rows = _rows(output)
    assert [r["status"] for r in rows] == ["ok", "error", "skipped", "skipped"] + ["ok"] * 4
    assert rows[1]["error"] == "ReadTimeout timed out"
    assert [r["turn"] for r in rows[2:4]] == ["3", "4"]
    assert rows[2]["latency_budget"] == ""
    assert len(spy.estimates) == 6


def test_failed_session_creation(conversational_client, output: Path) -> None:
    class NoSessions(Spy):
        def request(self, method: str, url: str, **kwargs):
            if url == "/sessions":
                return httpx.Response(503, text="down")
            return super().request(method, url, **kwargs)

    spy = NoSessions(conversational_client[0])

    assert _run(spy, output, turns=3) == 0

    rows = _rows(output)
    assert [r["status"] for r in rows] == ["error", "skipped", "skipped"]
    assert rows[0]["error"] == "503 down"
    assert spy.estimates == []


def test_five_consecutive_failures_stop_the_run(
    conversational_client, output: Path, capsys
) -> None:
    spy = Spy(conversational_client[0], failures={n: 401 for n in range(2, 30)})

    assert _run(spy, output, repeats=2, turns=4) == 1

    assert [r["status"] for r in _rows(output)] == ["ok"] + ["error"] * 5
    assert len(spy.estimates) == 6
    assert "5 consecutive failed turns" in capsys.readouterr().out


def test_a_success_resets_the_failure_count(conversational_client, output: Path) -> None:
    failures = {n: 502 for n in (1, 2, 3, 4, 6, 7, 8, 9)}
    spy = Spy(conversational_client[0], failures=failures)

    assert _run(spy, output, turns=10) == 0
    assert len(_rows(output)) == 10


def test_programming_errors_are_not_swallowed(conversational_client, output: Path) -> None:
    spy = Spy(conversational_client[0], failures={2: KeyError("metadata")})

    with pytest.raises(KeyError):
        _run(spy, output, turns=3)

    assert [r["status"] for r in _rows(output)] == ["ok"]


def test_each_row_is_on_disk_before_the_next_turn(conversational_client, output: Path) -> None:
    seen: list[int] = []
    spy = Spy(conversational_client[0], on_estimate=lambda: seen.append(len(_rows(output))))

    _run(spy, output, turns=3)

    assert seen == [0, 1, 2]


def test_overwrite_by_default_and_append_on_request(spy, output: Path) -> None:
    _run(spy, output, turns=2)
    _run(spy, output, turns=1)
    assert len(_rows(output)) == 1
    assert len(_raw(output)) == 1

    _run(spy, output, "--append", turns=2)
    assert len(_rows(output)) == 3
    assert len(_raw(output)) == 3
    assert output.read_text(encoding="utf-8").count(HEADER) == 1


def test_append_to_a_missing_file_writes_the_header(spy, output: Path) -> None:
    _run(spy, output, "--append", turns=1)

    assert output.read_text(encoding="utf-8").splitlines()[0] == HEADER


def test_append_refuses_another_header(spy, output: Path) -> None:
    output.write_text("scenario,turn\ngrowing,1\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        _run(spy, output, "--append")

    assert exit_info.value.code == 2
    assert output.read_text(encoding="utf-8") == "scenario,turn\ngrowing,1\n"
    assert spy.calls == []


@pytest.mark.parametrize(
    "bad",
    [
        ["--scenarios", "growing,nope"],
        ["--scenarios", ""],
        ["--attachment-sizes", "5,x"],
        ["--attachment-sizes", "-5"],
        ["--attachment-sizes", ""],
        ["--repeats", "0"],
        ["--turns", "0"],
        ["--turns", "21"],
        ["--latency-budget-ms", "-1"],
        ["--cost-budget-usd", "nan"],
        ["--cost-budget-usd", "-0.1"],
    ],
)
def test_bad_arguments_stop_before_any_call(spy, output: Path, bad: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run.main(["--output", str(output), *bad], client=spy)

    assert exit_info.value.code == 2
    assert spy.calls == []
    assert not output.exists()


def test_defaults() -> None:
    args = run.build_parser().parse_args([])

    assert args.http is None
    assert args.scenarios == ["growing", "pivot", "contradiction"]
    assert args.attachment_sizes == [0, 5, 20, 50, 100]
    assert (args.repeats, args.turns) == (3, 20)
    assert (args.latency_budget_ms, args.cost_budget_usd) == (4000, 0.002)
    assert (args.output, args.append) == (Path("evals/stress/results.csv"), False)


def test_raw_jsonl_holds_summary_and_snapshot(spy, output: Path) -> None:
    _run(spy, output, scenarios="pivot", turns=2)

    first, second = _raw(output)
    assert set(first) == {
        "scenario", "attachment_kb", "repeat", "turn", "result_summary", "snapshot"
    }  # fmt: skip
    assert (first["scenario"], first["attachment_kb"], first["repeat"]) == ("pivot", 0, 1)
    assert first["result_summary"] == make_canned_result().summary
    assert second["snapshot"]["last_turn_observed"]["turn_index"] == 2
    assert second["snapshot"]["message_count"] == 4


def test_in_process_mode_uses_its_own_store(conversational_client, output: Path) -> None:
    # The fixture's fake estimation service stays in place, so no real call is possible.
    _client, fixture_store = conversational_client

    assert run.main(["--output", str(output), "--scenarios", "growing",
                     "--attachment-sizes", "0", "--repeats", "1", "--turns", "2"]) == 0  # fmt: skip

    assert [r["status"] for r in _rows(output)] == ["ok", "ok"]
    assert len(fixture_store) == 0
    assert get_session_store not in app.dependency_overrides
