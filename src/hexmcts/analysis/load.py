"""Load the results CSV into a typed pandas DataFrame and validate the schema."""
from __future__ import annotations

import os

import pandas as pd

from hexmcts.experiments.logging import CSV_COLUMNS

_INT_COLUMNS = (
    "schema_version",
    "n_walls",
    "board_size",
    "game_index",
    "swap",
    "game_seed",
    "sims_a",
    "sims_b",
    "winner_player",
    "is_draw",
    "move_count",
    "a_total_sims",
    "b_total_sims",
)
_FLOAT_COLUMNS = (
    "a_score",          # 0, 0.5, or 1 (draw = 0.5)
    "a_total_move_time_s",
    "b_total_move_time_s",
    "a_avg_move_time_s",
    "b_avg_move_time_s",
    "duration_s",
)


def load_results(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the CSV, asserting the column list + order match the pinned schema."""
    df = pd.read_csv(path)
    if list(df.columns) != CSV_COLUMNS:
        raise ValueError(
            f"CSV schema mismatch: expected columns {CSV_COLUMNS}, got {list(df.columns)}"
        )
    for col in _INT_COLUMNS:
        df[col] = df[col].astype("int64")
    for col in _FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    return df
