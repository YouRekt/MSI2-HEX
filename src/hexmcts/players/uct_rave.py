"""UCT + RAVE player: per-node AMAF statistics and a beta-blended selection score.

Reward convention (D9 R2+R8): +1 win / 0 loss / 0.5 draw, scored from the perspective
of the player who moved INTO a node. A draw occurs when the board is full and winner()
returns None; z is set to 0.5 in that case. RAVE's AMAF update reuses the same outcome
z (D9 R2). All randomness flows through the passed np.random.Generator (D9 R3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from hexmcts.engine import Move


def beta(*, n: int, n_amaf: int, k: int) -> float:
    """RAVE weight on the AMAF mean, Silver's minimum-MSE schedule.

        beta = n_amaf / (n + n_amaf + 4*n*n_amaf / k)

    As real visits ``n`` grow, beta -> 0 and selection converges to plain UCT.
    With abundant AMAF and few real visits, beta -> 1. ``k`` is the RAVE-equivalence
    parameter. ``k == 0`` disables RAVE entirely (beta == 0).
    """
    if k <= 0 or n_amaf <= 0:
        return 0.0
    denom = n + n_amaf + (4.0 * n * n_amaf) / k
    if denom <= 0.0:
        return 0.0
    return n_amaf / denom


@dataclass
class RaveNode:
    """A search-tree node holding both real (UCT) and AMAF (RAVE) per-child stats."""

    untried_moves: list[Move]
    move: Move | None = None
    parent: RaveNode | None = None
    player_to_move: int = 0
    children: dict[Move, RaveNode] = field(default_factory=dict)

    n: dict[Move, int] = field(default_factory=dict)
    w: dict[Move, float] = field(default_factory=dict)
    n_amaf: dict[Move, int] = field(default_factory=dict)
    w_amaf: dict[Move, float] = field(default_factory=dict)

    n_self: int = 0

    def __post_init__(self) -> None:
        for m in self.untried_moves:
            self.n.setdefault(m, 0)
            self.w.setdefault(m, 0.0)
            self.n_amaf.setdefault(m, 0)
            self.w_amaf.setdefault(m, 0.0)

    def real_update(self, move: Move, z: float) -> None:
        self.n[move] = self.n.get(move, 0) + 1
        self.w[move] = self.w.get(move, 0.0) + z

    def q(self, move: Move) -> float:
        c = self.n.get(move, 0)
        return self.w[move] / c if c > 0 else 0.0

    def amaf_update(self, move: Move, z: float) -> None:
        self.n_amaf[move] = self.n_amaf.get(move, 0) + 1
        self.w_amaf[move] = self.w_amaf.get(move, 0.0) + z

    def q_amaf(self, move: Move) -> float:
        c = self.n_amaf.get(move, 0)
        return self.w_amaf[move] / c if c > 0 else 0.0
