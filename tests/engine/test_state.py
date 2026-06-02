# tests/engine/test_state.py
from hexmcts.engine.state import GameState, HexConfig


def cfg(n_walls=0):
    return HexConfig(size=9, n_walls=n_walls)

def test_new_game_empty_and_p1_to_move():
    s = GameState.new_game(cfg(), seed=1)
    assert s.current_player == 1
    assert len(s.legal_moves()) == 81
    assert not s.is_terminal()
    assert s.winner() is None

def test_apply_is_functional():
    s = GameState.new_game(cfg(), seed=1)
    s2 = s.apply(40)
    assert 40 in s.legal_moves()        # original unchanged
    assert 40 not in s2.legal_moves()
    assert s2.current_player == 2
    assert s.current_player == 1

def test_clone_independent():
    s = GameState.new_game(cfg(), seed=1)
    c = s.clone()
    c.make(40)
    assert 40 in s.legal_moves()

def test_walls_count_matches_config():
    s = GameState.new_game(cfg(n_walls=10), seed=3)
    assert len(s.walls) == 10
