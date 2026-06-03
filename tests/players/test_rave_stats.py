# tests/players/test_rave_stats.py
import numpy as np
import pytest

from hexmcts.players.uct_rave import RaveNode, beta


def test_beta_zero_when_no_amaf_samples():
    assert beta(n=10, n_amaf=0, k=1000) == 0.0


def test_beta_one_when_no_real_visits():
    assert beta(n=0, n_amaf=5, k=1000) == 1.0


def test_beta_both_zero_is_zero():
    assert beta(n=0, n_amaf=0, k=1000) == 0.0


def test_beta_k_zero_collapses_to_uct():
    assert beta(n=3, n_amaf=50, k=0) == 0.0
    assert beta(n=1, n_amaf=1, k=0) == 0.0


def test_beta_matches_silver_minimum_mse_form():
    n, n_amaf, k = 7, 12, 1000
    expected = n_amaf / (n + n_amaf + (4.0 * n * n_amaf) / k)
    assert beta(n=n, n_amaf=n_amaf, k=k) == pytest.approx(expected)


def test_beta_decays_to_zero_as_real_visits_grow():
    k = 1000
    n_amaf = 50
    betas = [beta(n=n, n_amaf=n_amaf, k=k) for n in (1, 10, 100, 1000, 10000, 100000)]
    assert all(b1 >= b2 for b1, b2 in zip(betas, betas[1:], strict=False))
    assert betas[-1] < 0.01


def test_beta_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(0, 5000))
        n_amaf = int(rng.integers(0, 5000))
        b = beta(n=n, n_amaf=n_amaf, k=1000)
        assert 0.0 <= b <= 1.0


def test_rave_node_amaf_update_and_means():
    node = RaveNode(untried_moves=[10, 20, 30])
    node.amaf_update(20, 1.0)
    node.amaf_update(20, 0.0)
    node.amaf_update(10, 1.0)
    assert node.n_amaf[20] == 2
    assert node.w_amaf[20] == pytest.approx(1.0)
    assert node.q_amaf(20) == pytest.approx(0.5)
    assert node.n_amaf[10] == 1
    assert node.q_amaf(10) == pytest.approx(1.0)
    assert node.n_amaf[30] == 0
    assert node.q_amaf(30) == 0.0


def test_rave_node_real_update_and_means():
    node = RaveNode(untried_moves=[10, 20])
    node.real_update(10, 1.0)
    node.real_update(10, 0.0)
    assert node.n[10] == 2
    assert node.w[10] == pytest.approx(1.0)
    assert node.q(10) == pytest.approx(0.5)
    assert node.q(20) == 0.0


# ---------------------------------------------------------------------------
# Task 2: UCTRavePlayer — blended selection + AMAF backprop
# ---------------------------------------------------------------------------
from hexmcts.engine import GameState, HexConfig  # noqa: E402
from hexmcts.players.uct_rave import UCTRavePlayer  # noqa: E402


def _brute_force_amaf(sim_moves, player_to_move_at_node, z):
    """Oracle: first-occurrence-per-node AMAF over a recorded (player, move) list.

    ``sim_moves`` is the ordered list of (player_who_moved, move) for ONE simulation,
    covering tree descent + playout. For a node whose mover is ``player_to_move_at_node``,
    every move later in the simulation made BY THAT PLAYER is credited once (first
    occurrence) with outcome ``z``. Returns {move: (delta_n_amaf, delta_w_amaf)}.
    """
    credited: set[int] = set()
    out: dict[int, tuple[int, float]] = {}
    for player, move in sim_moves:
        if player != player_to_move_at_node:
            continue
        if move in credited:
            continue
        credited.add(move)
        out[move] = (1, z)
    return out


def test_amaf_backprop_matches_brute_force_oracle():
    # Drive one simulation deterministically and compare the root's AMAF deltas
    # against the brute-force first-occurrence oracle over the recorded move list.
    # 0 walls => no draws, so z is always +1 or 0 (simplifies oracle comparison).
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=11)
    player = UCTRavePlayer(simulations=1, c=1.4, rave_equiv=1000)
    rng = np.random.default_rng(7)

    root, sim_moves, z = player._run_one_simulation_for_test(state, rng)

    # Root mover is the player to move at the root (== state.current_player).
    expected = _brute_force_amaf(sim_moves, root.player_to_move, z)
    for move, (dn, dw) in expected.items():
        assert root.n_amaf.get(move, 0) == dn, move
        assert root.w_amaf.get(move, 0.0) == pytest.approx(dw), move
    # Moves NOT made by the root mover get no AMAF credit at the root.
    root_mover_moves = {m for p, m in sim_moves if p == root.player_to_move}
    for move in root.n_amaf:
        if move not in root_mover_moves:
            assert root.n_amaf[move] == 0, move


def test_amaf_first_occurrence_guard_credits_once_per_node():
    # A move repeated by the same player within a simulation is credited at most once
    # per node. We construct a synthetic recorded list and replay backprop directly.
    # Uses _amaf_backprop_path with fixed z=1.0 (guard-only test; draw handling is
    # tested via _outcome_z in test_rollout_returns_none_on_draw).
    # 0 walls => no draws; fixed z avoids any winner dependency here.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=3)
    player = UCTRavePlayer(simulations=1, c=1.4, rave_equiv=1000)
    root = player._fresh_root(state)
    # Synthetic single simulation: mover-1 plays moves [10, 20], mover-2 plays [30],
    # mover-1 "re-plays" 10 (illegal in a real game, but exercises the guard).
    sim_moves = [(1, 10), (2, 30), (1, 20), (1, 10)]
    player._amaf_backprop_path([root], sim_moves, z=1.0)
    assert root.n_amaf[10] == 1  # credited once despite appearing twice for player 1
    assert root.n_amaf[20] == 1
    assert root.n_amaf.get(30, 0) == 0  # player-2 move, root mover is player 1


def test_rave_collapses_to_uct_when_k_zero():
    # With rave_equiv=0, beta==0 everywhere, so selection is pure UCT (no AMAF influence).
    # NOTE: we do NOT assert an exact move match with the baseline UCTPlayer — the framework
    # UCT has an MCTS-Solver and a different child-iteration/tie-break order, so bit-exact
    # parity is not achievable. We assert beta is identically 0 under k=0 and the move is legal.
    from hexmcts.players.uct_rave import beta
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=21)
    rave_off = UCTRavePlayer(simulations=200, c=1.4, rave_equiv=0)
    m = rave_off.choose_move(state, np.random.default_rng(123))
    assert m in state.legal_moves()
    # k=0 forces beta=0 regardless of AMAF counts (the RAVE term is fully disabled).
    assert beta(n=5, n_amaf=99, k=0) == 0.0


def test_rave_determinism_same_seed():
    state = GameState.new_game(HexConfig(size=9, n_walls=5), seed=4)
    p = UCTRavePlayer(simulations=300, c=1.4, rave_equiv=1000)
    m1 = p.choose_move(state, np.random.default_rng(55))
    p.reset()
    m2 = p.choose_move(state, np.random.default_rng(55))
    assert m1 == m2


def test_rave_returns_legal_move():
    state = GameState.new_game(HexConfig(size=9, n_walls=10), seed=9)
    p = UCTRavePlayer(simulations=150, c=1.4, rave_equiv=1000)
    m = p.choose_move(state, np.random.default_rng(1))
    assert m in state.legal_moves()
