# tests/players/test_heuristic.py
import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player
from hexmcts.players.heuristic import HeuristicPlayer, conn_dist


def _rng(seed=0):
    return np.random.default_rng(seed)


def _empty():
    return GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)


def test_heuristic_is_a_player():
    p: Player = HeuristicPlayer()
    assert isinstance(p, Player)
    assert p.name == "heuristic"


def test_conn_dist_empty_board_equals_size_for_both():
    s = _empty()
    assert conn_dist(s, 1) == s.n
    assert conn_dist(s, 2) == s.n


def test_conn_dist_zero_when_connected():
    s = _empty()
    n = s.n
    for r in range(n):
        s.make(r * n + 0)
        if r < n - 1:
            s.make(r * n + (n - 1))
    assert s.winner() == 1
    assert conn_dist(s, 1) == 0


def test_conn_dist_decreases_on_near_connected_position():
    s = _empty()
    n = s.n
    for r in range(n - 1):
        s.make(r * n + 0)
        s.make(r * n + (n - 1))
    before = conn_dist(s, 1)
    assert before == 1
    after_state = s.apply((n - 1) * n + 0)
    assert conn_dist(after_state, 1) == 0
    assert conn_dist(after_state, 1) < before


def test_heuristic_picks_completing_move():
    s = _empty()
    n = s.n
    for r in range(n - 1):
        s.make(r * n + 0)
        s.make(r * n + (n - 1))
    assert s.current_player == 1
    win_move = (n - 1) * n + 0
    chosen = HeuristicPlayer().choose_move(s, _rng(0))
    assert chosen == win_move


def test_heuristic_returns_legal_move_without_mutation():
    s = _empty()
    before = s.board.copy()
    before_player = s.current_player
    mv = HeuristicPlayer().choose_move(s, _rng(0))
    assert mv in s.legal_moves()
    assert np.array_equal(s.board, before)
    assert s.current_player == before_player


def test_heuristic_deterministic_under_fixed_rng():
    s = _empty()
    a = HeuristicPlayer().choose_move(s, _rng(5))
    b = HeuristicPlayer().choose_move(s, _rng(5))
    assert a == b
