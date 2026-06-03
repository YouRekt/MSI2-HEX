from hexmcts.experiments.configs import ExperimentConfig
from hexmcts.experiments.sweep import resolve_swap

CFG = ExperimentConfig(
    pairing_id="uct_vs_heuristic",
    player_a_key="uct",
    player_b_key="heuristic",
    wall_set="A",
    n_walls=0,
    sims_a=500,
    sims_b=0,
    games_per_config=40,
)


def test_swap0_a_is_p1_a_wins_when_color1_wins():
    res = resolve_swap(CFG, swap=0, winner_player=1)
    assert res.p1_key == "uct"
    assert res.winner_key == "uct"
    assert res.a_score == 1
    assert res.is_draw == 0


def test_swap0_b_wins_when_color2_wins():
    res = resolve_swap(CFG, swap=0, winner_player=2)
    assert res.p1_key == "uct"
    assert res.winner_key == "heuristic"
    assert res.a_score == 0
    assert res.is_draw == 0


def test_swap1_a_is_p2_a_wins_when_color2_wins():
    res = resolve_swap(CFG, swap=1, winner_player=2)
    assert res.p1_key == "heuristic"  # B moved first when swapped
    assert res.winner_key == "uct"    # A played color 2 and color 2 won
    assert res.a_score == 1
    assert res.is_draw == 0


def test_swap1_b_wins_when_color1_wins():
    res = resolve_swap(CFG, swap=1, winner_player=1)
    assert res.p1_key == "heuristic"
    assert res.winner_key == "heuristic"
    assert res.a_score == 0
    assert res.is_draw == 0


def test_draw_scores_half_for_each_side():
    # winner_player=None signals a draw (R8).
    res = resolve_swap(CFG, swap=0, winner_player=None)
    assert res.p1_key == "uct"
    assert res.winner_key == "draw"
    assert res.a_score == 0.5
    assert res.is_draw == 1


def test_draw_score_same_regardless_of_swap():
    # Both swap orientations of a draw must yield a_score=0.5.
    res0 = resolve_swap(CFG, swap=0, winner_player=None)
    res1 = resolve_swap(CFG, swap=1, winner_player=None)
    assert res0.a_score == 0.5
    assert res1.a_score == 0.5
    assert res0.winner_key == "draw"
    assert res1.winner_key == "draw"
