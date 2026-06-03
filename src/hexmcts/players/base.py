"""The Player strategy Protocol (architecture D9 R1) and the trivial RandomPlayer."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from hexmcts.engine import GameState, Move


@runtime_checkable
class Player(Protocol):
    name: str

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move: ...

    def reset(self) -> None: ...


class RandomPlayer:
    """Uniform-random legal move drawn from the passed generator. `reset` is a no-op."""

    def __init__(self, name: str = "random") -> None:
        self.name = name

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        moves = state.legal_moves()
        return int(rng.choice(moves))

    def reset(self) -> None:
        return None
