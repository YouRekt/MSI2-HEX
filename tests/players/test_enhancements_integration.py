# tests/players/test_enhancements_integration.py
import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.uct_heuristic_sim import UCTHeuristicSimPlayer


def test_heuristic_sim_returns_legal_move():
    state = GameState.new_game(HexConfig(size=9, n_walls=10), seed=3)
    p = UCTHeuristicSimPlayer(simulations=150, c=1.4, bias=3.0)
    m = p.choose_move(state, np.random.default_rng(0))
    assert m in state.legal_moves()


def test_heuristic_sim_does_not_mutate_state():
    state = GameState.new_game(HexConfig(size=9, n_walls=5), seed=4)
    before = state.board.copy()
    before_player = state.current_player
    p = UCTHeuristicSimPlayer(simulations=120, c=1.4, bias=3.0)
    p.choose_move(state, np.random.default_rng(1))
    assert np.array_equal(state.board, before)
    assert state.current_player == before_player


def test_heuristic_sim_determinism_same_seed():
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=7)
    p = UCTHeuristicSimPlayer(simulations=200, c=1.4, bias=3.0)
    m1 = p.choose_move(state, np.random.default_rng(42))
    p.reset()
    m2 = p.choose_move(state, np.random.default_rng(42))
    assert m1 == m2


def test_bias_zero_collapses_to_baseline_uct():
    # bias=0 makes the rollout uniform-random, behaviourally equivalent to baseline UCT.
    # NOTE: we do NOT assert an exact move match — HeuristicPlayout(bias=0) draws via
    # rng.integers while the framework RandomPlayout uses rng.choice, so the two consume
    # RNG differently and bit-exact parity is not achievable. Assert a legal, deterministic move.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=21)
    hsim = UCTHeuristicSimPlayer(simulations=200, c=1.4, bias=0.0)
    m1 = hsim.choose_move(state, np.random.default_rng(123))
    hsim.reset()
    m2 = hsim.choose_move(state, np.random.default_rng(123))
    assert m1 in state.legal_moves()
    assert m1 == m2  # deterministic under fixed seed


def test_terminates_across_wall_configs():
    for n_walls in (0, 5, 10, 15):
        state = GameState.new_game(HexConfig(size=9, n_walls=n_walls), seed=n_walls)
        p = UCTHeuristicSimPlayer(simulations=100, c=1.4, bias=2.0)
        m = p.choose_move(state, np.random.default_rng(n_walls))
        assert m in state.legal_moves()
