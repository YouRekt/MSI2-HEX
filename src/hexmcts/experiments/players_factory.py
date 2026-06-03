"""Map a player key + sim budget to a constructed Player.

Centralizes player construction so config rows stay declarative. Depends only on the
hexmcts.players public surface (sub-projects 3/4): UCTPlayer, HeuristicPlayer,
UCTRavePlayer, UCTHeuristicSimPlayer. The rule-based heuristic ignores the sim budget.
"""
from __future__ import annotations

from hexmcts.players import (
    HeuristicPlayer,
    Player,
    UCTHeuristicSimPlayer,
    UCTPlayer,
    UCTRavePlayer,
)

PLAYER_KEYS = ("uct", "rave", "uct_heur", "heuristic")


def make_player(key: str, sims: int) -> Player:
    """Construct the Player for a config key at the given per-move simulation budget."""
    if key == "uct":
        return UCTPlayer(simulations=sims)
    if key == "rave":
        return UCTRavePlayer(simulations=sims)
    if key == "uct_heur":
        return UCTHeuristicSimPlayer(simulations=sims)
    if key == "heuristic":
        return HeuristicPlayer()  # rule-based: no simulations
    raise ValueError(f"unknown player key {key!r}; expected one of {PLAYER_KEYS}")
