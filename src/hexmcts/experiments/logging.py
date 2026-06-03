"""CSV schema ownership: exact column order + schema_version, deterministic game-seed
derivation, and resumable append/read helpers.

One CSV row == one game. winner_player/move_count/per-move times/sims come from the
sub-project-3 GameResult; winner_key/a_score/is_draw are the harness's swap resolution (sweep.py).
"""
from __future__ import annotations

import csv
import hashlib
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

# Bumped only on incompatible CSV changes. Asserted by the schema test.
# v2: renamed a_won -> a_score (values 0/0.5/1), added is_draw (0/1),
#     winner_player now uses 0 as a draw sentinel; winner_key "draw" on draw.
SCHEMA_VERSION = 2

# Exact column order (27 columns). The schema test pins this verbatim.
CSV_COLUMNS: list[str] = [
    "run_id",
    "git_sha",
    "schema_version",
    "pairing_id",
    "wall_set",
    "n_walls",
    "board_size",
    "game_index",
    "swap",
    "game_seed",
    "player_a_key",
    "player_b_key",
    "sims_a",
    "sims_b",
    "p1_key",
    "winner_player",  # 1 or 2; 0 = draw sentinel
    "winner_key",  # player key of winner, or "draw"
    "a_score",  # A's score: 1 win, 0.5 draw, 0 loss
    "is_draw",  # 1 if the game was a draw, else 0
    "move_count",
    "a_total_move_time_s",
    "b_total_move_time_s",
    "a_avg_move_time_s",
    "b_avg_move_time_s",
    "a_total_sims",
    "b_total_sims",
    "duration_s",
]

# 64-bit mask for the derived game seed.
_MASK_64 = (1 << 64) - 1

# Columns whose values identify a logical game row (for resumable dedupe).
ROW_KEY_FIELDS = (
    "run_id",
    "pairing_id",
    "wall_set",
    "sims_a",
    "sims_b",
    "game_index",
    "swap",
)


def derive_game_seed(
    run_seed: int,
    pairing_id: str,
    wall_set: str,
    sims_a: int,
    sims_b: int,
    game_index: int,
) -> int:
    """Deterministic 64-bit game seed (D9 R3/R5/R7).

    Uses a stable cross-process hash (blake2b over a canonical string) so the same inputs
    always yield the same seed regardless of PYTHONHASHSEED. Same seed -> identical wall
    layout + identical playout RNG -> bit-for-bit replay.

    NOTE (D9 R7): `swap` is deliberately NOT an input. Both color-swapped games of a logical
    (config, game_index) MUST share this seed so they face the *identical* wall layout —
    that is what isolates first-move advantage. Seating (who is color 1) is decided by the
    sweep loop, and the per-player RNG streams differ by seat via SeedSequence(seed).spawn(2).
    """
    payload = "|".join(
        str(part)
        for part in (run_seed, pairing_id, wall_set, sims_a, sims_b, game_index)
    )
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK_64


def row_key(row: Mapping[str, object]) -> tuple:
    """Identity tuple used to skip rows already present (resumable sweeps)."""
    return tuple(_coerce_key(field, row[field]) for field in ROW_KEY_FIELDS)


def _coerce_key(field: str, value: object) -> object:
    # Integer-valued identity fields are normalized so CSV-read strings match in-memory ints.
    if field in ("sims_a", "sims_b", "game_index", "swap"):
        return int(value)
    return value


def append_rows(path: str | os.PathLike[str], rows: Iterable[Mapping[str, object]]) -> None:
    """Append rows to the CSV, writing the header exactly once when the file is created."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="raise")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in CSV_COLUMNS})


def read_rows(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Read all rows back as dicts (string values; analysis layer re-types via pandas)."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def existing_row_keys(path: str | os.PathLike[str]) -> set[tuple]:
    """Identity keys already present, so a resumed sweep skips completed games."""
    return {row_key(row) for row in read_rows(path)}
