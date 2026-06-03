from pathlib import Path

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results
from hexmcts.analysis.plots import (
    HypothesisResult,
    plot_h1,
    plot_h2,
    plot_h3,
    plot_h4,
    write_summary,
)

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def _agg():
    return aggregate_configs(load_results(FIXTURE))


def test_h1_passes_and_writes_png(tmp_path):
    png, res = plot_h1(_agg(), tmp_path)
    assert isinstance(res, HypothesisResult)
    assert res.passed is True
    assert abs(res.statistic - 0.75) < 1e-9
    assert res.threshold == 0.60
    assert Path(png).exists() and Path(png).stat().st_size > 0


def test_h2_passes_and_writes_png(tmp_path):
    png, res = plot_h2(_agg(), tmp_path)
    assert res.passed is True
    assert abs(res.statistic - 0.75) < 1e-9
    assert res.threshold == 0.55
    assert Path(png).exists()


def test_h3_passes_both_panels(tmp_path):
    png, res = plot_h3(_agg(), tmp_path)
    assert res.passed is True   # win-rate delta 0.25 >= 0.10 AND time ratio 4.0 >= 2.0
    assert Path(png).exists()


def test_h4_judged_on_game_length_not_mirror_winrate(tmp_path):
    # Option A (PM, 2026-06-03): H4's verdict is the spec's concrete clause -- average game
    # length shortens by >= 10% from 5->15 walls. The mirror-match (UCT-vs-UCT) win-rate is
    # ~0.5 by construction and is NOT part of the pass condition; the "skuteczność" change is
    # reported via draw-rate. Fixture: B mean length 50 -> D mean length 30 = 0.40 drop.
    png, res = plot_h4(_agg(), tmp_path)
    assert res.passed is True
    assert abs(res.statistic - 0.40) < 1e-9   # statistic is the game-length drop, not win-rate
    assert res.threshold == 0.10
    assert "draw_rate" in res.detail          # effectiveness change reported via draws
    assert "win" not in res.detail.lower()    # no mirror-match win-rate in the verdict
    assert Path(png).exists()


def test_h5_uct_heur_writes_png_and_result(tmp_path):
    from hexmcts.analysis.plots import plot_h5_uct_heur
    png, res = plot_h5_uct_heur(_agg(), tmp_path)
    assert isinstance(res, HypothesisResult)
    assert abs(res.statistic - 0.75) < 1e-9   # win_rate_A of uct_heur vs uct in the fixture
    assert Path(png).exists() and Path(png).stat().st_size > 0


def test_write_summary_writes_csv_with_all_hypotheses(tmp_path):
    agg = _agg()
    results = [
        plot_h1(agg, tmp_path)[1],
        plot_h2(agg, tmp_path)[1],
        plot_h3(agg, tmp_path)[1],
        plot_h4(agg, tmp_path)[1],
    ]
    summary_path = write_summary(results, tmp_path)
    assert Path(summary_path).exists()
    text = Path(summary_path).read_text()
    for h in ("H1", "H2", "H3", "H4"):
        assert h in text
