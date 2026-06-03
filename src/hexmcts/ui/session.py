"""Human-test session CSV row builder + append (results/ui_sessions.csv schema)."""
from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from hexmcts.engine import GameState

# Exact schema/order from the design doc. Do not reorder.
SESSION_COLUMNS: list[str] = [
    "timestamp",
    "tester_id",
    "seed",
    "wall_config",
    "n_walls",
    "ai_variant",
    "human_player",
    "winner",
    "human_won",
    "n_moves",
    "game_time_s",
    "difficulty_rating",
]

# Architecture D5: experiment wall configs A/B/C/D.
WALL_CONFIGS: dict[str, int] = {"A": 0, "B": 5, "C": 10, "D": 15}

DEFAULT_RESULTS_PATH = Path("results") / "ui_sessions.csv"


def build_session_row(
    *,
    state: GameState,
    tester_id: str,
    seed: int,
    wall_config: str,
    ai_variant: str,
    human_player: int,
    n_moves: int,
    game_time_s: float,
    difficulty_rating: int,
) -> dict[str, Any]:
    """Build one CSV row dict with exactly SESSION_COLUMNS keys from a finished game.

    ``winner`` is 1 or 2 for a normal win, or 0 for a draw (walls can fill the
    board without either player connecting). ``human_won`` is False on a draw.
    """
    raw_winner = state.winner()   # PlayerId | None; None means draw
    winner_col = raw_winner if raw_winner is not None else 0
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tester_id": tester_id,
        "seed": seed,
        "wall_config": wall_config,
        "n_walls": WALL_CONFIGS[wall_config],
        "ai_variant": ai_variant,
        "human_player": human_player,
        "winner": winner_col,          # 0 = draw, 1/2 = winning player
        "human_won": raw_winner == human_player,  # False when draw (None != human_player)
        "n_moves": n_moves,
        "game_time_s": game_time_s,
        "difficulty_rating": difficulty_rating,
    }


def append_session_row(path: str | os.PathLike[str], row: dict[str, Any]) -> None:
    """Append one row to the CSV, writing the header only if the file is new/empty."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not p.exists()) or p.stat().st_size == 0
    with open(p, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SESSION_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in SESSION_COLUMNS})
