"""Rule-based baseline opponent (no MCTS).

Scores every legal move by a wall-aware connection-distance metric plus weighted attack/block/
wall-cut/center terms. Deterministic given the state; rng only breaks exact ties (D6: no global
state, no first-index bias).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId
from hexmcts.engine.geometry import raw_neighbors, to_rc

_INF = 1 << 30


def conn_dist(state: GameState, player: PlayerId) -> int:
    """Minimum additional own stones to connect `player`'s two edges on the wall-aware graph.

    0-1 BFS: entering an own stone costs 0, an empty cell costs 1, an opponent stone is blocked.
    Returns 0 if already connected, a large sentinel if no path exists.
    """
    n = state.n
    opp = 2 if player == 1 else 1
    if player == 1:    # VERTICAL: top row -> bottom row
        sources = [c for c in range(n)]                       # cells (0, c) => index c
        is_target = lambda i: i // n == n - 1                 # noqa: E731
    else:              # HORIZONTAL: left col -> right col
        sources = [r * n for r in range(n)]                   # cells (r, 0)
        is_target = lambda i: i % n == n - 1                  # noqa: E731

    dist = [_INF] * (n * n)
    dq: deque[int] = deque()
    for src in sources:
        if state.board[src] == opp:
            continue
        cost = 0 if state.board[src] == player else 1
        if cost < dist[src]:
            dist[src] = cost
            (dq.appendleft if cost == 0 else dq.append)(src)

    best = _INF
    while dq:
        cur = dq.popleft()
        d = dist[cur]
        if d > best:
            continue
        if is_target(cur):
            best = min(best, d)
            continue
        for nb in state.neighbors(cur):       # wall-aware adjacency
            if state.board[nb] == opp:
                continue
            step = 0 if state.board[nb] == player else 1
            nd = d + step
            if nd < dist[nb]:
                dist[nb] = nd
                (dq.appendleft if step == 0 else dq.append)(nb)
    return best


def wall_isolation(state: GameState, cell: Move) -> int:
    """How many of `cell`'s six geometric axis-edges are removed by walls (boxed-in = weak)."""
    n = state.n
    geo = list(raw_neighbors(cell, n))
    open_edges = sum(1 for nb in state.neighbors(cell))
    return len(geo) - open_edges


def central_bonus(state: GameState, cell: Move) -> float:
    """Higher near the board center; 1.0 at center, decaying to 0.0 at the corners."""
    n = state.n
    r, c = to_rc(cell, n)
    mid = (n - 1) / 2.0
    max_d = 2.0 * mid
    d = abs(r - mid) + abs(c - mid)
    return 1.0 - (d / max_d if max_d else 0.0)


class HeuristicPlayer:
    """Picks the legal move maximizing a hand-weighted Hex score."""

    def __init__(self, *, w_attack: float = 1.0, w_block: float = 0.8,
                 w_center: float = 0.3, w_wallcut: float = 0.5,
                 center_decay_plies: int = 12, name: str = "heuristic") -> None:
        self.w_attack = w_attack
        self.w_block = w_block
        self.w_center = w_center
        self.w_wallcut = w_wallcut
        self.center_decay_plies = center_decay_plies
        self.name = name

    def reset(self) -> None:
        return None

    def _score(self, state: GameState, move: Move,
               cd_me_before: int, cd_opp_before: int, move_number: int) -> float:
        me = state.current_player
        opp = 2 if me == 1 else 1
        after = state.apply(move)
        cd_me_after = conn_dist(after, me)
        cd_opp_after = conn_dist(after, opp)
        attack = self.w_attack * (cd_me_before - cd_me_after)
        block = self.w_block * (cd_opp_after - cd_opp_before)
        wallcut = self.w_wallcut * wall_isolation(state, move)
        decay = max(0.0, 1.0 - move_number / self.center_decay_plies)
        center = self.w_center * decay * central_bonus(state, move)
        return attack + block - wallcut + center

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        me = state.current_player
        opp = 2 if me == 1 else 1
        cd_me_before = conn_dist(state, me)
        cd_opp_before = conn_dist(state, opp)
        move_number = int(np.count_nonzero(state.board))

        best_score = -float("inf")
        best_moves: list[Move] = []
        for mv in state.legal_moves():
            sc = self._score(state, mv, cd_me_before, cd_opp_before, move_number)
            if sc > best_score:
                best_score, best_moves = sc, [mv]
            elif sc == best_score:
                best_moves.append(mv)
        if len(best_moves) == 1:
            return best_moves[0]
        return int(best_moves[int(rng.integers(len(best_moves)))])
