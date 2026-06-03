"""Per-config aggregation: swap-cancelled win rate, draw rate, std, per-swap split, means.

A config is keyed by (pairing_id, wall_set, sims_a, sims_b). win_rate_A = mean(a_score) over
all rows (both swap values; draws contribute 0.5) — this is the first-move-advantage-cancelled
win rate. draw_rate = mean(is_draw) per config. Per-swap win rates are reported so a large
gap flags a first-move artifact rather than algorithm strength.
"""
from __future__ import annotations

import pandas as pd

CONFIG_KEYS = ["pairing_id", "wall_set", "sims_a", "sims_b"]


def _swap_win_rate(group: pd.DataFrame, swap_value: int) -> float:
    sub = group[group["swap"] == swap_value]
    if len(sub) == 0:
        return float("nan")
    return float(sub["a_score"].mean())


def aggregate_configs(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-game rows into one aggregate row per config."""
    records: list[dict[str, object]] = []
    for keys, group in df.groupby(CONFIG_KEYS, sort=False):
        pairing_id, wall_set, sims_a, sims_b = keys
        records.append(
            {
                "pairing_id": pairing_id,
                "wall_set": wall_set,
                "sims_a": int(sims_a),
                "sims_b": int(sims_b),
                "player_a_key": group["player_a_key"].iloc[0],
                "player_b_key": group["player_b_key"].iloc[0],
                "n_walls": int(group["n_walls"].iloc[0]),
                "n_games": int(len(group)),
                "win_rate_A": float(group["a_score"].mean()),   # draws count as 0.5
                "draw_rate": float(group["is_draw"].mean()),     # fraction of drawn games
                "a_score_std": float(group["a_score"].std(ddof=0)),
                "win_rate_A_swap0": _swap_win_rate(group, 0),
                "win_rate_A_swap1": _swap_win_rate(group, 1),
                "mean_move_count": float(group["move_count"].mean()),
                "move_count_std": float(group["move_count"].std(ddof=0)),
                "avg_a_move_time_s": float(group["a_avg_move_time_s"].mean()),
                "avg_b_move_time_s": float(group["b_avg_move_time_s"].mean()),
                "mean_a_total_sims": float(group["a_total_sims"].mean()),
                "mean_b_total_sims": float(group["b_total_sims"].mean()),
            }
        )
    return pd.DataFrame.from_records(records)
