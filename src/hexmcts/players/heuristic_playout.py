# src/hexmcts/players/heuristic_playout.py
"""HeuristicPlayout: a Hex-aware PlayoutPolicy that samples moves softmax-weighted by a
cheap connection/blocking/wall-cut heuristic. bias=0 reduces exactly to a uniform rollout.

All randomness flows through the passed np.random.Generator (D9 R3). Scores reuse the
engine's wall-aware adjacency (via GameState.neighbors), so walls are respected automatically.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId


def _conn_dist(state: GameState, player: PlayerId) -> int:
    """Min additional own stones to complete an edge-to-edge connection for ``player``.

    0/1-cost BFS on the wall-aware graph: own stones cost 0, empty cells cost 1, opponent
    stones are impassable. Mirrors the heuristic player's ``conn_dist`` (sub-project 3).
    Returns a large sentinel if no path exists.
    """
    n = state.n
    opp = 2 if player == 1 else 1
    if player == 1:  # VERTICAL: top row -> bottom row
        sources = [0 * n + c for c in range(n)]
        is_target = lambda i: i // n == n - 1  # noqa: E731
    else:  # HORIZONTAL: left col -> right col
        sources = [r * n + 0 for r in range(n)]
        is_target = lambda i: i % n == n - 1  # noqa: E731

    INF = n * n + 1
    dist = [INF] * (n * n)
    dq: deque[int] = deque()
    for s in sources:
        if state.board[s] == opp:
            continue
        d0 = 0 if state.board[s] == player else 1
        if d0 < dist[s]:
            dist[s] = d0
            if d0 == 0:
                dq.appendleft(s)
            else:
                dq.append(s)
    best = INF
    while dq:
        cur = dq.popleft()
        d = dist[cur]
        if is_target(cur):
            best = min(best, d)
            continue
        for nb in state.neighbors(cur):
            if state.board[nb] == opp:
                continue
            step = 0 if state.board[nb] == player else 1
            nd = d + step
            if nd < dist[nb]:
                dist[nb] = nd
                if step == 0:
                    dq.appendleft(nb)
                else:
                    dq.append(nb)
    return best


def _wall_isolation(state: GameState, cell: Move) -> int:
    """How many of ``cell``'s six geometric edges are removed by walls (boxed-in => weak)."""
    n = state.n
    r, c = divmod(cell, n)
    geo = 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n:
            geo += 1
    # neighbors() already drops wall-severed edges; the gap is the walled count.
    open_edges = sum(1 for _ in state.neighbors(cell))
    walled = geo - open_edges
    return walled


def move_scores(state: GameState, legal: list[Move]) -> np.ndarray:
    """Per-cell heuristic score for the player to move. Higher = more attractive.

    score(m) =  (conn_before_me - conn_after_me)        # advance my own connection
             +  (conn_after_opp - conn_before_opp)       # set the opponent back
             -  wall_isolation(m)                        # penalize boxed-in cells
    Feature weights start equal (design [PRODUCT]); sub-project 5 tunes them.
    """
    me = state.current_player
    opp = 2 if me == 1 else 1
    conn_before_me = _conn_dist(state, me)
    conn_before_opp = _conn_dist(state, opp)

    scores = np.empty(len(legal), dtype=np.float64)
    for i, m in enumerate(legal):
        child = state.apply(m)  # functional; does not mutate state
        conn_after_me = _conn_dist(child, me)
        conn_after_opp = _conn_dist(child, opp)
        attack = conn_before_me - conn_after_me
        block = conn_after_opp - conn_before_opp
        scores[i] = attack + block - _wall_isolation(state, m)
    return scores


class HeuristicPlayout:
    """PlayoutPolicy: softmax-weighted Hex-aware rollout. bias=0 => uniform random."""

    def __init__(self, *, bias: float = 3.0) -> None:
        self.bias = bias

    # --- PlayoutPolicy.rollout: play to terminal, return winner or None on draw ---
    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        while not state.is_terminal():
            state.make(self._sample_move(state, rng))
        return state.winner()

    # --- RAVE hook: same rollout but returns the ordered (player, move) list ---
    def rollout_recording(
        self, state: GameState, rng: np.random.Generator
    ) -> list[tuple[int, int]]:
        moves: list[tuple[int, int]] = []
        while not state.is_terminal():
            m = self._sample_move(state, rng)
            moves.append((state.current_player, m))
            state.make(m)
        return moves

    # --- weighted sampling over sorted legal moves (deterministic ordering) ---
    def _sample_move(self, state: GameState, rng: np.random.Generator) -> Move:
        legal = sorted(state.legal_moves())
        if self.bias == 0.0:
            # Exact uniform: same RNG draw a pure-random policy uses (collapse guarantee).
            return int(legal[int(rng.integers(len(legal)))])
        scores = move_scores(state, legal)
        # Numerically stable softmax: subtract max before exp.
        z = self.bias * scores
        z -= z.max()
        weights = np.exp(z)
        weights /= weights.sum()
        idx = int(rng.choice(len(legal), p=weights))
        return int(legal[idx])
