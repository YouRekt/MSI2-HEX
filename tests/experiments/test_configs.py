from dataclasses import FrozenInstanceError

import pytest

from hexmcts.experiments.configs import (
    DEFAULT_GAMES_PER_CONFIG,
    SIMS_HIGH,
    SIMS_STANDARD,
    WALL_SETS,
    ExperimentConfig,
    build_matrix,
)


def test_wall_sets_are_abcd_0_5_10_15():
    assert WALL_SETS == {"A": 0, "B": 5, "C": 10, "D": 15}


def test_sim_budget_constants():
    assert SIMS_STANDARD == 500
    assert SIMS_HIGH == 2000
    assert DEFAULT_GAMES_PER_CONFIG == 40
    assert DEFAULT_GAMES_PER_CONFIG % 2 == 0 and DEFAULT_GAMES_PER_CONFIG >= 20


def test_experiment_config_is_frozen_with_expected_fields():
    c = ExperimentConfig(
        pairing_id="uct_vs_heuristic",
        player_a_key="uct",
        player_b_key="heuristic",
        wall_set="A",
        n_walls=0,
        sims_a=500,
        sims_b=0,
        games_per_config=40,
    )
    assert c.pairing_id == "uct_vs_heuristic"
    assert c.n_walls == 0
    with pytest.raises(FrozenInstanceError):
        c.n_walls = 5  # frozen


def test_build_matrix_only_emits_even_games_per_config():
    for c in build_matrix():
        assert c.games_per_config % 2 == 0


def test_build_matrix_n_walls_matches_wall_set():
    for c in build_matrix():
        assert c.n_walls == WALL_SETS[c.wall_set]


def test_matrix_contains_h1_uct_vs_heuristic_all_wall_sets():
    h1 = [c for c in build_matrix() if c.pairing_id == "uct_vs_heuristic"]
    assert {c.wall_set for c in h1} == {"A", "B", "C", "D"}
    for c in h1:
        assert c.player_a_key == "uct" and c.player_b_key == "heuristic"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == 0


def test_matrix_contains_h2_rave_vs_uct_at_500():
    h2 = [c for c in build_matrix() if c.pairing_id == "rave_vs_uct"]
    assert h2, "H2 pairing missing"
    for c in h2:
        assert c.player_a_key == "rave" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD


def test_matrix_h3_isolates_budget_with_fixed_opponent():
    # H3 must vary ONLY player A's sim budget while the opponent stays at 500 sims.
    # A symmetric self-play (e.g. 2000 vs 2000) has win_rate_A ~= 0.5 by construction,
    # so it can never show a budget effect -- the treatment arm must be 2000 vs 500.
    h3 = [c for c in build_matrix() if c.pairing_id == "uct_budget"]
    budgets = {(c.sims_a, c.sims_b) for c in h3}
    assert (SIMS_STANDARD, SIMS_STANDARD) in budgets  # baseline: 500 vs 500
    assert (SIMS_HIGH, SIMS_STANDARD) in budgets       # treatment: 2000 vs 500
    # plot_h3 selects the two arms by sims_a, so sims_a must be unique per config.
    assert len({c.sims_a for c in h3}) == len(h3)
    for c in h3:
        assert c.player_a_key == "uct" and c.player_b_key == "uct"
        assert c.sims_b == SIMS_STANDARD  # opponent budget held fixed across arms


def test_matrix_contains_h4_fixed_uct_pairing_across_walls_b_and_d():
    h4 = [c for c in build_matrix() if c.pairing_id == "uct_walls"]
    wall_sets = {c.wall_set for c in h4}
    assert "B" in wall_sets and "D" in wall_sets
    for c in h4:
        assert c.player_a_key == "uct" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD


def test_matrix_exercises_all_four_algorithms():
    # Spec 4.1: UCT, RAVE, UCT+heuristic-sim, heuristic must all appear in the matrix.
    keys = set()
    for c in build_matrix():
        keys.add(c.player_a_key)
        keys.add(c.player_b_key)
    assert {"uct", "rave", "uct_heur", "heuristic"} <= keys


def test_matrix_contains_uct_heur_vs_uct_at_500():
    rows = [c for c in build_matrix() if c.pairing_id == "uct_heur_vs_uct"]
    assert rows, "uct_heur_vs_uct pairing missing"
    for c in rows:
        assert c.player_a_key == "uct_heur" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD
        assert c.wall_set == "A"  # open board isolates the playout-policy delta (like H2)
