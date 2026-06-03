# tests/engine/test_win_detection.py
import numpy as np

from hexmcts.engine.geometry import to_index
from hexmcts.engine.state import GameState, HexConfig


def cfg():
    return HexConfig(size=9, n_walls=0)


def test_p1_vertical_win():
    # P1 fills an entire column (col 0): connects row0..row8 -> top..bottom.
    s = GameState.new_game(cfg(), seed=1)
    n = s.n
    for r in range(n):
        # P1 move
        s.make(to_index(r, 0, n))
        if r < n - 1:
            # P2 filler move somewhere harmless
            s.make(to_index(r, n - 1, n))
    assert s.winner() == 1


def test_p2_horizontal_win():
    # P2 fills an entire row (row 0): connects col0..col8 -> left..right.
    s = GameState.new_game(cfg(), seed=1)
    n = s.n
    for c in range(n):
        # P1 filler move in the last row, harmless for P2's row-0 connection
        s.make(to_index(n - 1, c, n))
        # P2 move along row 0
        s.make(to_index(0, c, n))
        if s.is_terminal():
            break
    assert s.winner() == 2


def test_make_undo_roundtrip_equals_apply():
    s = GameState.new_game(cfg(), seed=7)
    moves = [40, 41, 30, 50, 31]
    # functional chain
    f = s
    for m in moves:
        f = f.apply(m)
    # mutating chain then undo back to start
    snapshot_board = s.board.copy()
    for m in moves:
        s.make(m)
    assert np.array_equal(s.board, f.board)
    assert s.current_player == f.current_player
    assert s.winner() == f.winner()
    for _ in moves:
        s.undo()
    assert np.array_equal(s.board, snapshot_board)
    assert s.current_player == 1
    assert isinstance(s.current_player, int)  # not a numpy scalar (JSON-safe downstream)
    assert s.winner() is None


def _bfs_win(state, player) -> bool:
    # Independent oracle: BFS over same-color, wall-aware adjacency between the player's edges.
    n = state.n
    from collections import deque

    if player == 1:
        src = [to_index(0, c, n) for c in range(n) if state.board[to_index(0, c, n)] == 1]

        def target(i):
            return i // n == n - 1

    else:
        src = [to_index(r, 0, n) for r in range(n) if state.board[to_index(r, 0, n)] == 2]

        def target(i):
            return i % n == n - 1

    seen, q = set(src), deque(src)
    while q:
        cur = q.popleft()
        if target(cur):
            return True
        for nb in state.neighbors(cur):
            if nb not in seen and state.board[nb] == player:
                seen.add(nb)
                q.append(nb)
    return False


def test_dsu_matches_bfs_oracle_on_random_games():
    rng = np.random.default_rng(123)
    for seed in range(15):
        s = GameState.new_game(HexConfig(9, 5), seed=seed)
        while not s.is_terminal():
            mv = int(rng.choice(s.legal_moves()))
            mover = s.current_player
            s.make(mv)
            # after each move, DSU winner must agree with BFS oracle for the mover
            assert (s.winner() == mover) == _bfs_win(s, mover)
            # the non-mover can never appear to win from the mover's move
            if s.winner() is None:
                assert not _bfs_win(s, 3 - mover)
        assert s.winner() in (1, 2)
