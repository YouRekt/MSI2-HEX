# src/hexmcts/players/uct_heuristic_sim.py
"""UCTHeuristicSimPlayer: baseline UCT with the random rollout swapped for HeuristicPlayout.

No new search logic — it composes the sub-project-3 UCTPlayer with the heuristic policy via
the PlayoutPolicy seam. bias=0 makes the rollout uniform, collapsing to baseline UCT.
"""
from __future__ import annotations

import math

import numpy as np

from hexmcts.engine import GameState, Move
from hexmcts.players.heuristic_playout import HeuristicPlayout
from hexmcts.players.uct import UCTPlayer

SQRT2 = math.sqrt(2.0)


class UCTHeuristicSimPlayer:
    """Implements the Player Protocol by delegating to a UCTPlayer with HeuristicPlayout."""

    def __init__(self, *, simulations: int, c: float = SQRT2, bias: float = 3.0) -> None:
        self.name = f"uct-hsim-{simulations}-b{bias}"
        self.bias = bias
        self._inner = UCTPlayer(
            simulations=simulations, c=c, playout=HeuristicPlayout(bias=bias)
        )

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        return self._inner.choose_move(state, rng)

    def reset(self) -> None:
        self._inner.reset()
