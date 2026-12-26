"""Tables of the stress report, computed from a small hand-made CSV."""

import csv

import pytest

from evals.stress.run import COLUMNS
from evals.stress.summarize import load_rows, main, percentile, render


def _row(turn, *, kb=0, scenario="growing", status="ok", **values):
    row = {"scenario": scenario, "attachment_kb": kb, "repeat": 1, "turn": turn, "status": status}
    if status == "ok":
        row |= {
            "tokens_in": 2000,
            "cost_usd": 0.001,
            "latency_ms": 1000,
            "cache_hit_kind": "none",
        }
    return row | values


def _write(tmp_path, rows):
    path = tmp_path / "results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _table_row(text, section, *cells):
    """The cells of the first table row under ``section`` that starts with ``cells``."""
    body = text.split(f"## {section}", 1)[1].split("\n## ", 1)[0]
    for line in body.splitlines():
        found = [cell.strip() for cell in line.strip("|").split("|")]
        if found[: len(cells)] == list(cells):
            return found
    raise AssertionError(f"no row {cells} in {section!r}:\n{body}")


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([30, 10, 20], 50, 20),
        ([30, 10, 20], 95, 30),  # n=3: P95 is the maximum
        ([10, 20, 30, 40], 50, 20),  # nearest rank, no interpolation
        (list(range(1, 21)), 95, 19),
    ],
)
def test_percentile_is_nearest_rank(values, p, expected):
    assert percentile(values, p) == expected


def test_summary_row_and_blank_cells(tmp_path):
    rows = [
        _row(1, latency_ms=100),
        _row(2, latency_ms=300, memory_drift=0.5, cache_hit_kind="exact"),
        _row(3, latency_ms=200, memory_drift=1.0),
        _row(1, kb=5, attachment_recall=1),
        _row(1, kb=5, attachment_recall=0, repeat=2),
    ]
    text = render(load_rows(_write(tmp_path, rows)))

    assert _table_row(text, "Summary", "growing", "0")[2:] == [
        "3", "0", "200", "300", "0.003000", "33%", "0%", "0.750", "n/a",
    ]  # fmt: skip
    assert _table_row(text, "Summary", "growing", "5")[-2:] == ["n/a", "1/2"]
    assert "nearest rank" in text


def test_failed_rows_are_counted_and_listed(tmp_path):
    rows = [
        _row(1, latency_ms=100),
        _row(2, status="error", error="502 boom"),
        _row(3, status="skipped"),
    ]
    text = render(load_rows(_write(tmp_path, rows)))

    assert "Rows: 3 (ok 1, error 1, skipped 1)" in text
    assert "502 boom" in text
    summary = _table_row(text, "Summary", "growing", "0")
    assert summary[2:6] == ["1", "2", "100", "100"]


def test_cumulative_cost_and_turn_ratio(tmp_path):
    rows = [_row(turn, cost_usd=turn / 1000) for turn in range(1, 21)]
    rows.append(_row(1, kb=5, cost_usd=9))  # attachment sessions stay out
    text = render(load_rows(_write(tmp_path, rows)))

    assert _table_row(text, "Curve 2", "growing")[1:] == [
        "0.001000", "0.006000", "0.021000", "0.055000", "0.210000",
        "0.001000", "0.007000", "0.020000", "20.00x",
    ]  # fmt: skip


def test_cumulative_cost_is_not_available_after_a_failed_turn(tmp_path):
    rows = [_row(1), _row(2, status="error"), _row(3)]
    text = render(load_rows(_write(tmp_path, rows)))

    assert _table_row(text, "Curve 2", "growing")[1:4] == ["0.001000", "n/a", "n/a"]


def test_memory_drift_curve(tmp_path):
    rows = [_row(1), _row(2, memory_drift=0.4, drift_nimbus=1)]
    text = render(load_rows(_write(tmp_path, rows)))

    assert _table_row(text, "Curve 3", "2")[1:] == ["0.400", "n/a", "n/a", "1.000", "n/a", "n/a"]


def test_latency_buckets(tmp_path):
    rows = [
        _row(1, tokens_in=2999, latency_ms=100),
        _row(2, tokens_in=3000, latency_ms=200),
        _row(3, tokens_in=25000, latency_ms=300),
    ]
    text = render(load_rows(_write(tmp_path, rows)))

    assert _table_row(text, "Curve 1", "under 3,000")[1:] == ["1", "100", "100"]
    assert _table_row(text, "Curve 1", "3,000-3,999")[1:] == ["1", "200", "200"]
    assert _table_row(text, "Curve 1", "12,000 and more")[1:] == ["1", "300", "300"]
    assert _table_row(text, "Curve 1", "4,000-4,999")[1:] == ["0", "n/a", "n/a"]


def test_main_prints_the_tables(tmp_path, capsys):
    path = _write(tmp_path, [_row(1)])

    assert main(["--input", str(path)]) == 0
    assert "## Curve 3" in capsys.readouterr().out
