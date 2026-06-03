"""Sweep loop + swap-resolution helpers.

The harness orchestrates only: it derives seeds, calls the sub-project-3 runner, resolves
A/B semantics from the engine's color-1/2 winner, derives per-player totals/means from the
MoveRecord list (D9 R4), and appends one CSV row per game. Resumable; BoardGenerationError
is caught and recorded as a skipped seed (rare safety net, D9 R5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from hexmcts.engine import BoardGenerationError, GameState, HexConfig
from hexmcts.experiments.runner import play_game

from .configs import ExperimentConfig
from .logging import (
    SCHEMA_VERSION,
    append_rows,
    derive_game_seed,
    existing_row_keys,
)
from .players_factory import make_player


@dataclass(frozen=True)
class SwapResolution:
    p1_key: str        # key of the player who actually moved first this game
    winner_key: str    # key of the player whose color won, or "draw"
    a_score: float     # A's score: 1 win, 0.5 draw, 0 loss
    is_draw: int       # 1 if the game was a draw, else 0


def resolve_swap(
    config: ExperimentConfig, swap: int, winner_player: int | None
) -> SwapResolution:
    """Map engine color winner (1/2, or None on draw) to A/B semantics given the swap flag.

    swap=0: A is color 1 (moves first), B is color 2.
    swap=1: A is color 2, B is color 1 (B moves first).

    Draw (R8): winner_player=None -> winner_key="draw", a_score=0.5, is_draw=1.
    """
    if swap == 0:
        color1_key, color2_key = config.player_a_key, config.player_b_key
    else:
        color1_key, color2_key = config.player_b_key, config.player_a_key

    p1_key = color1_key

    if winner_player is None:
        # Draw: both players score 0.5.
        return SwapResolution(p1_key=p1_key, winner_key="draw", a_score=0.5, is_draw=1)

    winner_key = color1_key if winner_player == 1 else color2_key
    # A's score is decided by which COLOR A played, not by key: in a self-pairing
    # (player_a_key == player_b_key) the keys are identical, so a key comparison would
    # always score A a win. A is color 1 when swap==0, color 2 when swap==1.
    a_color = 1 if swap == 0 else 2
    a_score = 1.0 if winner_player == a_color else 0.0
    return SwapResolution(p1_key=p1_key, winner_key=winner_key, a_score=a_score, is_draw=0)


@dataclass
class SweepSummary:
    games_written: int = 0
    games_skipped: int = 0           # skipped due to BoardGenerationError
    games_already_present: int = 0   # skipped because already logged (resumable)
    skipped_seeds: list[int] = field(default_factory=list)


def _per_player_stats(moves, color: int) -> tuple[float, float, int]:
    """Derive (total_time_s, avg_time_s, total_sims) for one color from the MoveRecord list.

    D9 R4: per-player aggregates are derived here, not read off the result struct.
    """
    times = [m.seconds for m in moves if m.player == color]
    sims = sum(m.simulations for m in moves if m.player == color)
    total_time = float(sum(times))
    avg_time = total_time / len(times) if times else 0.0
    return total_time, avg_time, int(sims)


def _build_row(
    config: ExperimentConfig,
    *,
    run_id: str,
    git_sha: str,
    game_index: int,
    swap: int,
    game_seed: int,
    result,
) -> dict[str, object]:
    # result.winner is PlayerId | None (None = draw, R8).
    winner_player_raw: int | None = result.winner
    res = resolve_swap(config, swap, winner_player_raw)
    # Color 1 = whoever moved first this game; color 2 = the other.
    # When swap=0: A is color 1, B is color 2.
    # When swap=1: B is color 1, A is color 2.
    a_color = 1 if swap == 0 else 2
    b_color = 2 if swap == 0 else 1
    a_total_t, a_avg_t, a_sims = _per_player_stats(result.moves, a_color)
    b_total_t, b_avg_t, b_sims = _per_player_stats(result.moves, b_color)
    # winner_player CSV value: 0 = draw sentinel, 1 or 2 otherwise.
    winner_player_csv = 0 if winner_player_raw is None else int(winner_player_raw)
    return {
        "run_id": run_id,
        "git_sha": git_sha,
        "schema_version": SCHEMA_VERSION,
        "pairing_id": config.pairing_id,
        "wall_set": config.wall_set,
        "n_walls": config.n_walls,
        "board_size": 9,
        "game_index": game_index,
        "swap": swap,
        "game_seed": game_seed,
        "player_a_key": config.player_a_key,
        "player_b_key": config.player_b_key,
        "sims_a": config.sims_a,
        "sims_b": config.sims_b,
        "p1_key": res.p1_key,
        "winner_player": winner_player_csv,
        "winner_key": res.winner_key,
        "a_score": res.a_score,
        "is_draw": res.is_draw,
        "move_count": int(result.n_moves),
        "a_total_move_time_s": a_total_t,
        "b_total_move_time_s": b_total_t,
        "a_avg_move_time_s": a_avg_t,
        "b_avg_move_time_s": b_avg_t,
        "a_total_sims": a_sims,
        "b_total_sims": b_sims,
        "duration_s": float(result.total_seconds),
    }


def run_sweep(
    matrix,
    *,
    run_seed: int,
    run_id: str,
    git_sha: str,
    out_path,
) -> SweepSummary:
    """Run every config x game_index x swap, appending one CSV row per game.

    Resumable: rows already present (by run_id + config + game_index + swap) are skipped.
    BoardGenerationError is caught and that seed recorded as skipped (D9 R5), never retried.
    """
    out = Path(out_path)
    summary = SweepSummary()
    present = existing_row_keys(out)

    for config in matrix:
        if config.games_per_config % 2 != 0:  # defensive; ExperimentConfig also enforces this
            raise ValueError("games_per_config must be even for swap balance")
        logical_games = config.games_per_config // 2
        for game_index in range(logical_games):
            # D9 R7: one seed per logical game, shared by both swap orientations so they
            # face the IDENTICAL wall layout. swap only decides seating below.
            seed = derive_game_seed(
                run_seed,
                config.pairing_id,
                config.wall_set,
                config.sims_a,
                config.sims_b,
                game_index,
            )

            # Check whether we can generate a board for this seed (both swaps would fail
            # identically since the seed is the same, so probe once and skip both if needed).
            hex_config = HexConfig(size=9, n_walls=config.n_walls)
            try:
                GameState.new_game(hex_config, seed)
            except BoardGenerationError:
                # Record a skip entry for each swap orientation that would have been played.
                for _swap in (0, 1):
                    key = (run_id, config.pairing_id, config.wall_set,
                           config.sims_a, config.sims_b, game_index, _swap)
                    if key not in present:
                        summary.games_skipped += 1
                        summary.skipped_seeds.append(seed)
                continue

            for swap in (0, 1):
                key = (
                    run_id,
                    config.pairing_id,
                    config.wall_set,
                    config.sims_a,
                    config.sims_b,
                    game_index,
                    swap,
                )
                if key in present:
                    summary.games_already_present += 1
                    continue

                player_a = make_player(config.player_a_key, config.sims_a)
                player_b = make_player(config.player_b_key, config.sims_b)
                # swap=0: A is color 1. swap=1: A is color 2 (B seated as color 1).
                p1, p2 = (player_a, player_b) if swap == 0 else (player_b, player_a)

                result = play_game(p1, p2, hex_config, seed, swap=False)

                row = _build_row(
                    config,
                    run_id=run_id,
                    git_sha=git_sha,
                    game_index=game_index,
                    swap=swap,
                    game_seed=seed,
                    result=result,
                )
                append_rows(out, [row])
                present.add(key)
                summary.games_written += 1

    return summary
