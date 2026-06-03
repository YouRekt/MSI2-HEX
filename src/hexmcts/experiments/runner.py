"""AI-vs-AI match runner (architecture D9 R3 RNG substreams, R4 result-struct ownership, R8 draws).

Returns clean structured records only; aggregation/CSV is sub-project 5's job.
GameResult.winner may be None when the game ends in a draw (full board, no winner — R8).
"""
from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from hexmcts.engine import GameState, HexConfig, Move, PlayerId
from hexmcts.players.base import Player


@dataclass(frozen=True)
class MoveRecord:
    ply: int
    player: PlayerId
    move: Move
    seconds: float
    simulations: int


@dataclass(frozen=True)
class GameResult:
    winner: PlayerId | None
    n_moves: int
    moves: list[MoveRecord]
    seed: int
    config: HexConfig
    p1_name: str
    p2_name: str
    swapped: bool
    total_seconds: float

    @property
    def is_draw(self) -> bool:
        return self.winner is None

    @property
    def winner_name(self) -> str | None:
        if self.winner == 1:
            return self.p1_name
        if self.winner == 2:
            return self.p2_name
        return None


def play_game(p1: Player, p2: Player, config: HexConfig, seed: int,
              swap: bool = False) -> GameResult:
    """Play one game. `swap=True` seats player `p1` as color 2 instead of color 1."""
    color1, color2 = (p2, p1) if swap else (p1, p2)
    color1.reset()
    color2.reset()

    ss1, ss2 = np.random.SeedSequence(seed).spawn(2)
    rng_by_color = {1: np.random.default_rng(ss1), 2: np.random.default_rng(ss2)}
    player_by_color = {1: color1, 2: color2}

    state = GameState.new_game(config, seed)
    cap = config.size * config.size
    records: list[MoveRecord] = []
    total_start = time.perf_counter()

    ply = 0
    while not state.is_terminal():
        assert ply < cap, "exceeded ply cap; is_terminal() must fire on a full board (R8)"
        mover = state.current_player
        player = player_by_color[mover]
        call_start = time.perf_counter()
        move = player.choose_move(state, rng_by_color[mover])
        call_seconds = time.perf_counter() - call_start
        assert move in state.legal_moves(), f"{player.name} returned illegal move {move}"
        seconds = float(getattr(player, "last_seconds", call_seconds))
        sims = int(getattr(player, "last_simulations", 0))
        records.append(MoveRecord(ply=ply, player=mover, move=move,
                                  seconds=seconds, simulations=sims))
        state.make(move)
        ply += 1

    total_seconds = time.perf_counter() - total_start
    winner = state.winner()
    return GameResult(
        winner=winner,
        n_moves=len(records),
        moves=records,
        seed=seed,
        config=config,
        p1_name=color1.name,
        p2_name=color2.name,
        swapped=swap,
        total_seconds=total_seconds,
    )


def play_match(a: Player, b: Player, config: HexConfig, seeds: Iterable[int],
               swap_colors: bool = True) -> list[GameResult]:
    """Run each seed once (and once swapped when `swap_colors`). Flat list of results."""
    results: list[GameResult] = []
    for seed in seeds:
        results.append(play_game(a, b, config, seed, swap=False))
        if swap_colors:
            results.append(play_game(a, b, config, seed, swap=True))
    return results
