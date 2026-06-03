import csv

from hexmcts.engine import GameState
from hexmcts.experiments.configs import ExperimentConfig
from hexmcts.experiments.logging import CSV_COLUMNS
from hexmcts.experiments.sweep import run_sweep

# A tiny matrix: 1 pairing, 2 wall sets, games_per_config=2, sims tiny -> fast in CI.
SMOKE_MATRIX = [
    ExperimentConfig("uct_vs_heuristic", "uct", "heuristic", "A", 0, 10, 0, 2),
    ExperimentConfig("uct_vs_heuristic", "uct", "heuristic", "B", 5, 10, 0, 2),
]


def test_smoke_sweep_writes_exact_columns_and_2x2_swap_rows(tmp_path):
    out = tmp_path / "results.csv"
    summary = run_sweep(
        SMOKE_MATRIX, run_seed=7, run_id="smoke", git_sha="deadbeef", out_path=out
    )
    with open(out, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    assert header == CSV_COLUMNS  # exact column set + order

    # 2 configs * (games_per_config//2 == 1 logical game) * 2 swap values = 4 rows.
    assert len(rows) == 4
    assert summary.games_written == 4
    assert summary.games_skipped == 0

    parsed = list(csv.DictReader(open(out, newline="")))
    # Each config has exactly one swap=0 and one swap=1 row (2x2 swap balance).
    for wall_set in ("A", "B"):
        sub = [r for r in parsed if r["wall_set"] == wall_set]
        assert sorted(int(r["swap"]) for r in sub) == [0, 1]
        # D9 R7: both swap orientations of a logical game share one game_seed (same walls).
        assert len({r["game_seed"] for r in sub}) == 1
        # winner_key/a_score are consistent with each other.
        for r in sub:
            if r["winner_key"] == "draw":
                assert float(r["a_score"]) == 0.5
                assert int(r["winner_player"]) == 0
                assert int(r["is_draw"]) == 1
            else:
                won = r["winner_key"] == r["player_a_key"]
                assert float(r["a_score"]) == (1.0 if won else 0.0)
                assert int(r["winner_player"]) in (1, 2)
                assert int(r["is_draw"]) == 0
            assert int(r["board_size"]) == 9


def test_sweep_is_resumable_skips_present_rows(tmp_path):
    out = tmp_path / "results.csv"
    run_sweep(SMOKE_MATRIX, run_seed=7, run_id="smoke", git_sha="deadbeef", out_path=out)
    first = list(csv.DictReader(open(out, newline="")))

    # Re-run identical sweep: nothing new should be written, no rows duplicated.
    summary2 = run_sweep(
        SMOKE_MATRIX, run_seed=7, run_id="smoke", git_sha="deadbeef", out_path=out
    )
    second = list(csv.DictReader(open(out, newline="")))
    assert len(second) == len(first) == 4
    assert summary2.games_written == 0


def test_sweep_records_skips_on_board_generation_error(tmp_path, monkeypatch):
    import hexmcts.experiments.sweep as sweep_mod
    from hexmcts.engine import BoardGenerationError

    out = tmp_path / "results.csv"

    real_new_game = GameState.new_game

    def boom(config, seed):
        # Force the first wall_set "A" config to raise; let others proceed normally.
        if config.n_walls == 0:
            raise BoardGenerationError("forced")
        return real_new_game(config, seed)

    monkeypatch.setattr(sweep_mod.GameState, "new_game", staticmethod(boom))

    summary = run_sweep(
        SMOKE_MATRIX, run_seed=7, run_id="smoke", git_sha="deadbeef", out_path=out
    )
    # Wall set A (2 swap rows) skipped; wall set B (2 swap rows) written.
    assert summary.games_skipped == 2
    assert summary.games_written == 2
    assert len(summary.skipped_seeds) == 2


def test_odd_games_per_config_rejected_before_running():
    import pytest

    # ExperimentConfig forbids odd games_per_config at construction.
    with pytest.raises(ValueError):
        ExperimentConfig("uct_vs_heuristic", "uct", "heuristic", "A", 0, 10, 0, 3)
