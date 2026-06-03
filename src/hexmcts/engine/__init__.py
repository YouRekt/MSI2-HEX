"""Hex game engine: board, walls, rules, win detection."""
from .geometry import AXES, NEIGHBOR_OFFSETS, raw_neighbors, to_index, to_rc
from .state import GameState, HexConfig, Move, PlayerId
from .walls import BoardGenerationError, Walls, both_players_connectable, edge_key, generate_walls

__all__ = [
    "GameState", "HexConfig", "Move", "PlayerId",
    "Walls", "edge_key", "generate_walls", "both_players_connectable", "BoardGenerationError",
    "AXES", "NEIGHBOR_OFFSETS", "raw_neighbors", "to_index", "to_rc",
]
