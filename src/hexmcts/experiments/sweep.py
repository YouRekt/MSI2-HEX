"""Sweep loop + swap-resolution helpers.

The harness orchestrates only: it derives seeds, calls the sub-project-3 runner, resolves
A/B semantics from the engine's color-1/2 winner, derives per-player totals/means from the
MoveRecord list (D9 R4), and appends one CSV row per game. Resumable; BoardGenerationError
is caught and recorded as a skipped seed (rare safety net, D9 R5).
"""
from __future__ import annotations

from dataclasses import dataclass

from .configs import ExperimentConfig


@dataclass(frozen=True)
class SwapResolution:
    p1_key: str        # key of the player who actually moved first this game
    winner_key: str    # key of the player whose color won, or "draw"
    a_score: float     # A's score: 1 win, 0.5 draw, 0 loss
    is_draw: int       # 1 if the game was a draw, else 0


def resolve_swap(
    config: ExperimentConfig, swap: int, winner_player: int | None
) -> SwapResolution:
    """Map engine color winner (1/2, or None on draw) to A/B semantics given the swap flag.

    swap=0: A is color 1 (moves first), B is color 2.
    swap=1: A is color 2, B is color 1 (B moves first).

    Draw (R8): winner_player=None -> winner_key="draw", a_score=0.5, is_draw=1.
    """
    if swap == 0:
        color1_key, color2_key = config.player_a_key, config.player_b_key
    else:
        color1_key, color2_key = config.player_b_key, config.player_a_key

    p1_key = color1_key

    if winner_player is None:
        # Draw: both players score 0.5.
        return SwapResolution(p1_key=p1_key, winner_key="draw", a_score=0.5, is_draw=1)

    winner_key = color1_key if winner_player == 1 else color2_key
    a_score = 1.0 if winner_key == config.player_a_key else 0.0
    return SwapResolution(p1_key=p1_key, winner_key=winner_key, a_score=a_score, is_draw=0)
