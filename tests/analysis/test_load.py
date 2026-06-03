from pathlib import Path

import pytest

from hexmcts.analysis.load import load_results
from hexmcts.experiments.logging import CSV_COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def test_load_returns_all_rows_with_expected_columns():
    df = load_results(FIXTURE)
    assert len(df) == 28
    for col in CSV_COLUMNS:
        assert col in df.columns


def test_load_types_numeric_columns():
    df = load_results(FIXTURE)
    assert df["a_score"].dtype.kind == "f"      # 0, 0.5, or 1 — stored as float
    assert df["is_draw"].dtype.kind in ("i", "u")
    assert df["move_count"].dtype.kind in ("i", "u")
    assert df["a_avg_move_time_s"].dtype.kind == "f"


def test_load_rejects_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    # Header missing 'a_score'.
    cols = [c for c in CSV_COLUMNS if c != "a_score"]
    bad.write_text(",".join(cols) + "\n")
    with pytest.raises(ValueError, match="schema"):
        load_results(bad)


def test_load_rejects_reordered_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    reordered = CSV_COLUMNS[::-1]
    bad.write_text(",".join(reordered) + "\n")
    with pytest.raises(ValueError, match="schema"):
        load_results(bad)
