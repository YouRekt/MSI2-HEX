import numpy as np
import pytest

from hexmcts.engine.walls import (
    BoardGenerationError,
    Walls,
    both_players_connectable,
    edge_key,
    generate_walls,
)


def test_edge_key_is_unordered():
    assert edge_key(3, 7) == edge_key(7, 3) == (3, 7)

def test_blocks_is_symmetric():
    w = Walls(frozenset({edge_key(0, 1)}))
    assert w.blocks(0, 1) and w.blocks(1, 0)
    assert not w.blocks(0, 9)

def test_count():
    w = Walls(frozenset({edge_key(0, 1), edge_key(5, 6)}))
    assert len(w) == 2

def test_generate_count_and_determinism():
    n = 9
    w1 = generate_walls(n, 10, np.random.default_rng(42))
    w2 = generate_walls(n, 10, np.random.default_rng(42))
    assert len(w1) == 10
    assert w1.blocked == w2.blocked          # same seed -> identical walls

def test_generated_board_is_solvable():
    n = 9
    for seed in range(20):
        w = generate_walls(n, 15, np.random.default_rng(seed))
        assert both_players_connectable(n, w)

def test_solvability_rejects_cut_off_player():
    # 2x2 board: block every edge between the top row {0,1} and bottom row {2,3},
    # so Player 1 (top<->bottom) has no path. Player 2 (left<->right) still connects
    # via the 0-1 edge, so the False verdict comes specifically from P1 being cut off.
    n = 2
    walls = Walls(frozenset({edge_key(0, 2), edge_key(1, 2), edge_key(1, 3)}))
    assert not both_players_connectable(n, walls)

def test_zero_walls():
    w = generate_walls(9, 0, np.random.default_rng(0))
    assert len(w) == 0

def test_impossible_raises():
    # Saturate a tiny board so no layout keeps both players connectable.
    with pytest.raises(BoardGenerationError):
        generate_walls(2, 100, np.random.default_rng(0))
