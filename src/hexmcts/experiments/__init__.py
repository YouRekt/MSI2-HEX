"""Experiment harness: config matrix, deterministic seeding, CSV-logging sweep."""
from .configs import ExperimentConfig, build_matrix
from .logging import CSV_COLUMNS, SCHEMA_VERSION, derive_game_seed
from .runner import GameResult, MoveRecord, play_game, play_match
from .sweep import SweepSummary, run_sweep

__all__ = [
    "ExperimentConfig",
    "build_matrix",
    "CSV_COLUMNS",
    "SCHEMA_VERSION",
    "derive_game_seed",
    "GameResult",
    "MoveRecord",
    "play_game",
    "play_match",
    "SweepSummary",
    "run_sweep",
]
