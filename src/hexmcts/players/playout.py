"""The PlayoutPolicy seam (sub-project 4 extends this) and the default RandomPlayout.

A policy plays a state to terminal and returns the winning PlayerId, or None on a draw
(R8: walls can produce a full board with no winner). It works on a clone via make/undo,
never mutating the state it is handed.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from hexmcts.engine import GameState, PlayerId


@runtime_checkable
class PlayoutPolicy(Protocol):
    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        ...


class RandomPlayout:
    """Uniform-random legal moves until terminal. The default simulation policy."""

    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        if state.is_terminal():
            return state.winner()
        sim = state.clone()
        while not sim.is_terminal():
            moves = sim.legal_moves()
            sim.make(int(rng.choice(moves)))
        return sim.winner()
