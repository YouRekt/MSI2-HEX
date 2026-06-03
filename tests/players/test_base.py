import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player, RandomPlayer


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_randomplayer_is_a_player():
    p: Player = RandomPlayer()
    assert isinstance(p, Player)
    assert isinstance(p.name, str) and p.name


def test_choose_move_returns_legal_move():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    mv = p.choose_move(s, _rng(7))
    assert mv in s.legal_moves()


def test_choose_move_does_not_mutate_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    before_board = s.board.copy()
    before_player = s.current_player
    before_legal = s.legal_moves()
    RandomPlayer().choose_move(s, _rng(3))
    assert np.array_equal(s.board, before_board)
    assert s.current_player == before_player
    assert s.legal_moves() == before_legal


def test_reset_is_callable_noop():
    RandomPlayer().reset()


def test_random_uses_passed_rng_deterministically():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    assert p.choose_move(s, _rng(42)) == p.choose_move(s, _rng(42))


def test_random_uses_no_global_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    picks = {p.choose_move(s, _rng(k)) for k in range(20)}
    assert len(picks) > 1
