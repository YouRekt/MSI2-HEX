from pathlib import Path

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def _row(agg, **filt):
    sub = agg
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    assert len(sub) == 1, f"expected exactly one row for {filt}, got {len(sub)}"
    return sub.iloc[0]


def test_win_rate_is_mean_a_score():
    agg = aggregate_configs(load_results(FIXTURE))
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    assert h1["win_rate_A"] == 0.75   # a_score=[1,1,1,0], draws contribute 0.5
    assert h1["n_games"] == 4


def test_h2_win_rate():
    agg = aggregate_configs(load_results(FIXTURE))
    h2 = _row(agg, pairing_id="rave_vs_uct", wall_set="A")
    assert h2["win_rate_A"] == 0.75   # a_score=[1,1,0,1]


def test_per_swap_breakdown_present():
    agg = aggregate_configs(load_results(FIXTURE))
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    # swap=0 rows a_score=[1,1] -> 1.0 ; swap=1 rows a_score=[1,0] -> 0.5
    assert h1["win_rate_A_swap0"] == 1.0
    assert h1["win_rate_A_swap1"] == 0.5


def test_budget_configs_distinguished_by_sims():
    agg = aggregate_configs(load_results(FIXTURE))
    low = _row(agg, pairing_id="uct_budget", sims_a=500)
    high = _row(agg, pairing_id="uct_budget", sims_a=2000)
    assert low["win_rate_A"] == 0.50    # a_score=[1,0,0,1]
    assert high["win_rate_A"] == 0.75   # a_score=[1,0,1,1]
    assert low["avg_a_move_time_s"] == 0.05
    assert high["avg_a_move_time_s"] == 0.20


def test_draw_rate_reported_per_config():
    agg = aggregate_configs(load_results(FIXTURE))
    # uct_walls D has one drawn row out of four -> draw_rate = 0.25
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert abs(d["draw_rate"] - 0.25) < 1e-9
    # H1 has no draws -> draw_rate = 0
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    assert h1["draw_rate"] == 0.0


def test_move_count_mean_per_wall_set():
    agg = aggregate_configs(load_results(FIXTURE))
    b = _row(agg, pairing_id="uct_walls", wall_set="B")
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert b["mean_move_count"] == 50.0
    assert d["mean_move_count"] == 30.0


def test_h4_d_win_rate_accounts_for_draw():
    # D a_score=[0,1,0,0.5] -> mean=0.375
    agg = aggregate_configs(load_results(FIXTURE))
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert abs(d["win_rate_A"] - 0.375) < 1e-9


def test_std_columns_exist_and_are_nonnegative():
    agg = aggregate_configs(load_results(FIXTURE))
    assert (agg["a_score_std"] >= 0).all()
    assert (agg["move_count_std"] >= 0).all()
