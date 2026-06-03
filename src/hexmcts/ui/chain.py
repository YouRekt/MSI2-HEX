"""Winning-chain extraction for end-of-game highlighting.

Pure engine query: finds a connected path of the winner's stones between their
two goal edges.  Runs once when the game terminal state is reached, not per
render frame.  No pygame import.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hexmcts.engine import GameState


def winning_chain(state: GameState) -> list[int]:
    """Return a connected path of the winner's stones from one goal edge to the other.

    Returns an empty list if there is no winner (game in progress, or draw).

    Parameters
    ----------
    state:
        A ``GameState`` instance (may be terminal or not).

    Returns
    -------
    list[int]
        Cell indices (move integers) forming a contiguous winning path.
        Empty when ``state.winner()`` is ``None``.
    """
    w = state.winner()
    if w is None:
        return []

    n = state.n

    if w == 1:
        # P1 connects top row (r==0) to bottom row (r==n-1).
        start_cells = [c for c in range(n) if state.board[c] == 1]

        def is_far_edge(cell: int) -> bool:
            return cell // n == n - 1

    else:
        # P2 connects left col (c==0) to right col (c==n-1).
        start_cells = [r * n for r in range(n) if state.board[r * n] == 2]

        def is_far_edge(cell: int) -> bool:
            return cell % n == n - 1

    # BFS from all start-edge cells owned by the winner simultaneously.
    parent: dict[int, int | None] = {cell: None for cell in start_cells}
    queue: deque[int] = deque(start_cells)
    far_end: int | None = None

    while queue and far_end is None:
        cell = queue.popleft()
        if is_far_edge(cell):
            far_end = cell
            break
        for nb in state.neighbors(cell):
            if nb not in parent and state.board[nb] == w:
                parent[nb] = cell
                queue.append(nb)

    if far_end is None:
        # Shouldn't happen when winner() is set, but return visited cells as fallback.
        return list(parent)

    # Reconstruct path from far_end back to the start edge.
    path: list[int] = []
    cur: int | None = far_end
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path
