"""Baseline UCT MCTS player (architecture D9 R2+R8 rewards, R6 robust-child selection).

Per choose_move: clone the root once, build a tree of lightweight _Node objects, and walk the
single clone with make/undo (no per-node GameState allocation). Four phases per simulation:
selection (UCT), expansion (one untried child), simulation (pluggable PlayoutPolicy),
backpropagation (+1 win / 0.5 draw / 0 loss in the mover-into-node perspective, per R8).

Terminal children are marked as "proved" on creation so that UCT immediately
concentrates the remaining budget on a guaranteed win and avoids proven losses.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId

from .playout import PlayoutPolicy, RandomPlayout

SQRT2 = math.sqrt(2.0)

# Sentinel: node outcome is not yet determined (distinct from None = draw).
_UNSET: Any = object()


class _Node:
    __slots__ = ("move", "parent", "to_move", "children", "untried", "n", "w", "proved")

    def __init__(self, move: Move | None, parent: _Node | None,
                 to_move: PlayerId, untried: list[Move]) -> None:
        self.move = move
        self.parent = parent
        self.to_move = to_move
        self.children: dict[Move, _Node] = {}
        self.untried = untried
        self.n = 0
        self.w = 0.0
        # _UNSET = outcome unknown; None = proved draw; PlayerId = proved winner.
        self.proved: Any = _UNSET


class UCTPlayer:
    """Classic four-phase UCT; final move = most-visited (robust) child."""

    def __init__(self, *, simulations: int, c: float = SQRT2,
                 playout: PlayoutPolicy | None = None, name: str | None = None) -> None:
        self.simulations = simulations
        self.c = c
        self.playout: PlayoutPolicy = playout if playout is not None else RandomPlayout()
        self.name = name if name is not None else f"uct-{simulations}"
        self.last_simulations = 0
        self.last_seconds = 0.0

    def reset(self) -> None:
        self.last_simulations = 0
        self.last_seconds = 0.0

    def _uct_score(self, child: _Node, parent_n: int) -> float:
        if child.proved is not _UNSET:
            if child.proved is None:
                # Proved draw: worth exactly 0.5 (R8), competes on its merits — a forced draw
                # must still be preferred over a proven loss (it would be, vs -inf).
                return 0.5
            # Proved win for the parent (parent's to_move player wins via this child).
            if child.proved == child.parent.to_move:  # type: ignore[union-attr]
                return math.inf
            # Proved loss for the parent (opponent wins); deprioritise entirely.
            return -math.inf
        if child.n == 0:
            return math.inf
        exploit = child.w / child.n
        explore = self.c * math.sqrt(math.log(parent_n) / child.n)
        return exploit + explore

    def _best_uct_child(self, node: _Node) -> _Node:
        # `best is None or` seeds best with the first child, so an all-proved-loss node
        # (every score -inf) still returns a child instead of leaving best None.
        best, best_val = None, -math.inf
        for child in node.children.values():
            val = self._uct_score(child, node.n)
            if best is None or val > best_val:
                best, best_val = child, val
        assert best is not None  # node.children is non-empty at every call site
        return best

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        start = time.perf_counter()
        sim = state.clone()
        root = _Node(move=None, parent=None,
                     to_move=sim.current_player, untried=sim.legal_moves())

        ran = 0
        for _ in range(self.simulations):
            node = root
            depth = 0
            while not node.untried and node.children and not sim.is_terminal():
                node = self._best_uct_child(node)
                sim.make(node.move)
                depth += 1
            if node.untried and not sim.is_terminal():
                idx = int(rng.integers(len(node.untried)))
                mv = node.untried.pop(idx)
                sim.make(mv)
                depth += 1
                terminal_now = sim.is_terminal()
                child = _Node(move=mv, parent=node,
                              to_move=sim.current_player,
                              untried=[] if terminal_now else sim.legal_moves())
                if terminal_now:
                    child.proved = sim.winner()  # None = draw, PlayerId = winner
                node.children[mv] = child
                node = child
            winner = self.playout.rollout(sim, rng)
            cur = node
            while cur is not None and cur.parent is not None:
                mover = cur.parent.to_move
                cur.n += 1
                if winner is None:
                    cur.w += 0.5
                elif mover == winner:
                    cur.w += 1.0
                cur = cur.parent
            root.n += 1
            for _ in range(depth):
                sim.undo()
            ran += 1

        self.last_simulations = ran
        self.last_seconds = time.perf_counter() - start
        return self._robust_child(root)

    def _robust_child(self, root: _Node) -> Move:
        def key(item: tuple[Move, _Node]) -> tuple[int, float, int]:
            mv, ch = item
            mean = ch.w / ch.n if ch.n else 0.0
            return (ch.n, mean, -mv)
        best_move, _ = max(root.children.items(), key=key)
        return best_move
