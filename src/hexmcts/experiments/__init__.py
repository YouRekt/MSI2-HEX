"""Experiment layer: AI-vs-AI match runner returning structured GameResult records."""
from .runner import GameResult, MoveRecord, play_game, play_match

__all__ = ["GameResult", "MoveRecord", "play_game", "play_match"]
