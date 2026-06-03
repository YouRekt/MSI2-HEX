import numpy as np

from hexmcts.engine import GameState, HexConfig, Move, PlayerId, Walls  # public API
from hexmcts.engine.geometry import to_index


def test_public_exports_exist():
    assert GameState and HexConfig and Walls
    assert PlayerId is int and Move is int


def test_no_draw_on_wall_free_board():
    # Classic Hex theorem: a full wall-free board always has exactly one winner.
    rng = np.random.default_rng(0)
    for seed in range(10):
        s = GameState.new_game(HexConfig(9, 0), seed=seed)
        order = list(range(81))
        rng.shuffle(order)
        for m in order:
            if s.is_terminal():
                break
            if s.board[m] == 0:
                s.make(m)
        assert s.winner() in (1, 2)


def test_full_walled_board_is_terminal_and_may_draw():
    # Walls remove edges, so the no-draw theorem no longer holds: a full board may have
    # no winner. The engine MUST report such a board terminal, or MCTS rollouts would hang
    # on an empty legal_moves() list.
    rng = np.random.default_rng(0)
    saw_draw = False
    for seed in range(200):
        s = GameState.new_game(HexConfig(9, 10), seed=seed)
        order = list(range(81))
        rng.shuffle(order)
        for m in order:
            if s.is_terminal():
                break
            if s.board[m] == 0:
                s.make(m)
        assert s.is_terminal()  # never stuck with no legal move and no winner
        assert s.winner() in (1, 2, None)
        if s.is_draw():
            assert s.winner() is None
            assert not s.legal_moves()
            saw_draw = True
    assert saw_draw  # draws genuinely occur at 10 walls — documents the behavior


def test_determinism_same_seed():
    a = GameState.new_game(HexConfig(9, 12), seed=99)
    b = GameState.new_game(HexConfig(9, 12), seed=99)
    assert a.walls.blocked == b.walls.blocked


def test_wall_severs_connectivity():
    # Place a wall on a specific edge; the two cells must not be neighbors.
    s = GameState.new_game(HexConfig(9, 0), seed=1)
    a, b = to_index(4, 4, 9), to_index(4, 5, 9)
    assert b in set(s.neighbors(a))
    from hexmcts.engine.walls import Walls as W
    from hexmcts.engine.walls import edge_key
    s2 = GameState(9, W(frozenset({edge_key(a, b)})))
    assert b not in set(s2.neighbors(a))
    assert a not in set(s2.neighbors(b))  # severing is symmetric
