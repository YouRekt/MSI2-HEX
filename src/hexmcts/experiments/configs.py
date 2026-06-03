"""Experiment matrix: declares pairings, wall sets, sim budgets and enumerates configs.

The matrix is built explicitly (not implicitly) so the exact set of runs is reviewable in
code and reproduced verbatim from the CSV. Each row maps to HexConfig(size=9, n_walls=...).
"""
from __future__ import annotations

from dataclasses import dataclass

# Wall sets fixed by architecture D5 / design: A/B/C/D = 0/5/10/15 walls on a 9x9 board.
WALL_SETS: dict[str, int] = {"A": 0, "B": 5, "C": 10, "D": 15}
BOARD_SIZE = 9

# Sim-budget constants (PRODUCT tunables, D9 R6). H1/H2 at 500; H3 compares 500 vs 2000.
SIMS_STANDARD = 500
SIMS_HIGH = 2000

# Rule-based heuristic player runs no simulations.
SIMS_NONE = 0

# games_per_config: >= 20 (spec), even (swap balance), default 40 (D9 R6).
DEFAULT_GAMES_PER_CONFIG = 40

# Explicit pairing declarations. Each tuple is (pairing_id, a_key, b_key).
PAIRINGS: dict[str, tuple[str, str]] = {
    "uct_vs_heuristic": ("uct", "heuristic"),  # H1
    "rave_vs_uct": ("rave", "uct"),  # H2
    "uct_budget": ("uct", "uct"),  # H3 (budget delta is the only variable)
    "uct_walls": ("uct", "uct"),  # H4 (walls are the only variable)
    "uct_heur_vs_uct": ("uct_heur", "uct"),  # spec 4.1: 4th algorithm vs baseline UCT
}


@dataclass(frozen=True)
class ExperimentConfig:
    pairing_id: str  # e.g. "uct_vs_heuristic"
    player_a_key: str  # "uct" | "rave" | "uct_heur" | "heuristic"
    player_b_key: str
    wall_set: str  # "A" | "B" | "C" | "D"
    n_walls: int  # 0 | 5 | 10 | 15  (board size fixed 9)
    sims_a: int  # sim budget per move for player A (0 for rule-based)
    sims_b: int
    games_per_config: int  # >= 20, even (swap balance)

    def __post_init__(self) -> None:
        if self.games_per_config < 2:
            raise ValueError(f"games_per_config must be >= 2, got {self.games_per_config}")
        if self.games_per_config % 2 != 0:
            raise ValueError(
                f"games_per_config must be even for swap balance, got {self.games_per_config}"
            )
        if self.wall_set not in WALL_SETS:
            raise ValueError(f"unknown wall_set {self.wall_set!r}")
        if self.n_walls != WALL_SETS[self.wall_set]:
            raise ValueError(
                f"n_walls {self.n_walls} does not match wall_set {self.wall_set}"
            )


def _config(
    pairing_id: str,
    wall_set: str,
    sims_a: int,
    sims_b: int,
    games_per_config: int,
) -> ExperimentConfig:
    a_key, b_key = PAIRINGS[pairing_id]
    return ExperimentConfig(
        pairing_id=pairing_id,
        player_a_key=a_key,
        player_b_key=b_key,
        wall_set=wall_set,
        n_walls=WALL_SETS[wall_set],
        sims_a=sims_a,
        sims_b=sims_b,
        games_per_config=games_per_config,
    )


def build_matrix(games_per_config: int = DEFAULT_GAMES_PER_CONFIG) -> list[ExperimentConfig]:
    """Enumerate the full experiment matrix covering hypotheses H1-H4."""
    configs: list[ExperimentConfig] = []

    # H1: UCT vs heuristic, all wall sets, UCT at 500 sims, heuristic at 0.
    for wall_set in WALL_SETS:
        configs.append(
            _config("uct_vs_heuristic", wall_set, SIMS_STANDARD, SIMS_NONE, games_per_config)
        )

    # H2: RAVE vs UCT, both at 500 sims, wall set A (open board isolates the algorithm delta).
    configs.append(_config("rave_vs_uct", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))

    # Spec 4.1 completeness: UCT with heuristic playouts vs vanilla UCT, both 500 sims,
    # open board (wall set A) so the only variable is the simulation policy.
    configs.append(_config("uct_heur_vs_uct", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))

    # H3: UCT self-pairing, wall set A. Budget is the ONLY variable, so the opponent is
    # held at 500 sims in both arms and only player A's budget changes: 500 (baseline,
    # win_rate_A ~= 0.5) vs 2000 (treatment). A symmetric 2000-vs-2000 arm would be ~0.5
    # by construction and could never reveal a budget effect.
    configs.append(_config("uct_budget", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))
    configs.append(_config("uct_budget", "A", SIMS_HIGH, SIMS_STANDARD, games_per_config))

    # H4: fixed UCT pairing at 500 sims across wall sets A->D (B vs D carry the headline delta).
    for wall_set in WALL_SETS:
        configs.append(
            _config("uct_walls", wall_set, SIMS_STANDARD, SIMS_STANDARD, games_per_config)
        )

    return configs
