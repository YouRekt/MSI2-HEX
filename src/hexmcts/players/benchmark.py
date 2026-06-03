# src/hexmcts/players/benchmark.py
"""Thin deterministic benchmark hook for sub-project 4 smoke tests.

play_match plays n_games between two Players and returns the number won (outright) by
player ``a``, alternating colors each game for Hex first-move fairness. A draw (winner
is None, R8) is counted as a win for neither player. It delegates to sub-project 3's
play_game (which owns RNG sub-streams + GameResult). The REAL statistically-significant
study lives in sub-project 5; this is a 2-game wiring smoke only.
"""
from __future__ import annotations

from hexmcts.engine import HexConfig
from hexmcts.experiments.runner import play_game


def play_match(a, b, n_games: int, base_seed: int, *, n_walls: int = 0) -> int:
    """Return how many of ``n_games`` player ``a`` wins outright (draws count for neither).

    Game g uses ``seed = base_seed + g`` so the match replays bit-for-bit. On even games
    ``a`` plays color 1; on odd games ``a`` plays color 2 (swap=True), so first-move
    advantage is shared. A draw (``result.winner is None``, R8) is not counted as a win
    for either player. The win is attributed to ``a`` only when ``result.winner`` equals
    the color ``a`` was seated as.
    """
    config = HexConfig(size=9, n_walls=n_walls)
    a_wins = 0
    for g in range(n_games):
        seed = base_seed + g
        swap = bool(g % 2)  # odd games: a plays color 2
        a.reset()
        b.reset()
        if not swap:
            result = play_game(a, b, config, seed, swap=False)
            a_color = 1
        else:
            # Seat a as color 2 by passing a as the swapped side.
            result = play_game(b, a, config, seed, swap=False)
            a_color = 2
        if result.winner == a_color:
            a_wins += 1
    return a_wins
