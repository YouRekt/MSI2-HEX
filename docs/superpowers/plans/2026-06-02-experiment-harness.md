# Experiment Harness + Results Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the reproducible experiment harness that enumerates the four-hypothesis config matrix, runs the sub-project-3 match runner over many seeds with color-swap, logs one CSV row per game, and the analysis layer that aggregates that CSV (swap-cancelled win rates, std dev, timing/sims means) and emits a PASS/FAIL plot per hypothesis.

**Architecture:** The harness *orchestrates and logs only* — it never implements game play or move selection. `configs.py` enumerates `ExperimentConfig` rows from explicit `PAIRINGS`/`WALL_SETS`/budget lists. `sweep.py` derives a deterministic `game_seed` per (config, game_index, swap), calls the existing `play_game` runner, derives per-player totals/means from the `GameResult.moves` list (architecture D9 R4), and appends rows through `logging.py`, which owns the exact CSV column order + `schema_version`. The analysis layer (`load.py`/`aggregate.py`/`plots.py`) reads the CSV with pandas, computes swap-cancelled `win_rate_A = mean(a_score)` (draws contribute 0.5), reports `draw_rate` per config, and writes one PNG + a PASS/FAIL line per hypothesis. All output goes to gitignored `results/`.

**Tech Stack:** Python 3.11+, NumPy (`SeedSequence`/`default_rng`), pandas, matplotlib + seaborn, pytest, ruff. Builds on `hexmcts.engine` (sub-project 1) and `hexmcts.players` (sub-projects 3/4: `Player`, `UCTPlayer`, `HeuristicPlayer`, RAVE/heuristic-sim players, `play_game`, `play_match`, `GameResult`, `MoveRecord`).

References: [experiment-harness design](../specs/2026-06-02-experiment-harness-design.md), [architecture decisions](../specs/2026-06-02-architecture-decisions.md) (D9 R3/R4/R5/R6), [mcts framework design](../specs/2026-06-02-mcts-framework-design.md) (the `play_game`/`GameResult`/`MoveRecord` contract this builds on), [engine plan](2026-06-02-hex-game-engine.md) (conventions: file layout, TDD step style, SHORT imperative commit messages, NO Co-Authored-By line).

**Conventions locked from upstream (do not re-decide):**
- Build on the sub-project-3 runner `play_game(p1, p2, config, seed, swap=False) -> GameResult`. `GameResult` carries `winner`, `n_moves`, `moves: list[MoveRecord]`, `seed`, `config`, `p1_name`, `p2_name`, `swapped`, `total_seconds`. `MoveRecord` carries `ply`, `player` (1/2), `move`, `seconds`, `simulations`.
- Per-player totals/means (`a_total_sims`, `a_avg_move_time_s`, etc.) are **DERIVED here** from the `MoveRecord` list (D9 R4), never read as fields off the struct.
- Players are built via a `players_factory` mapping a key (`"uct"`|`"rave"`|`"uct_heur"`|`"heuristic"`) + a sim budget to a `Player`.
- Reproducibility (D9 R3/R5/R7): `game_seed` is derived deterministically from `run_seed` + config + game_index (NOT swap, so both color-swapped games share one wall layout); the engine guarantees solvable boards by deterministic reroll, so `BoardGenerationError` is a rare safety-net skip, not the norm.
- Defaults (D9 R6): `games_per_config = 40` (even, ≥ 20); H3/H4 reference MCTS family = plain **UCT**.

---

## Draw handling (R8)

The engine now supports draws (walls can remove edges, breaking the classic no-draw theorem; ~12% of full random fills at 10 walls result in a draw). Architecture decision R8 (confirmed):

- `winner()` returns `PlayerId | None` — `None` signals a draw. `is_draw()` is also available on the game state.
- `GameResult.winner` is `PlayerId | None`; `GameResult.is_draw` is `bool`.
- A draw **scores 0.5** for each side. `win_rate_A = mean(a_score)` where `a_score ∈ {0, 0.5, 1}`.
- A separate `draw_rate` per config is reported alongside `win_rate_A`.

CSV impact (schema_version bumped to 2): `winner_player` uses sentinel `0` on a draw (1 or 2 otherwise); `winner_key` is `"draw"` on a draw; `a_won` is **renamed to `a_score`** (values 0, 0.5, or 1); `is_draw` int column (0/1) is added. See Task 3 for the full column list.

---

## File structure

```
src/hexmcts/experiments/__init__.py        # re-exports: ExperimentConfig, build_matrix, run_sweep, derive_game_seed
src/hexmcts/experiments/configs.py         # ExperimentConfig dataclass + PAIRINGS, WALL_SETS, budgets, build_matrix()
src/hexmcts/experiments/players_factory.py # make_player(key, sims) -> Player ; PLAYER_KEYS
src/hexmcts/experiments/logging.py         # CSV_COLUMNS, SCHEMA_VERSION, derive_game_seed, append_rows, read_rows, existing_row_keys
src/hexmcts/experiments/sweep.py           # run_sweep(): configs x game_index x swap loop; resumable; BoardGenerationError skip
src/hexmcts/experiments/cli.py             # python -m hexmcts.experiments run|analyze
src/hexmcts/experiments/__main__.py        # delegates to cli.main()

src/hexmcts/analysis/__init__.py           # re-exports: load_results, aggregate_configs, plot helpers
src/hexmcts/analysis/load.py               # load_results(path) -> validated DataFrame (+ derived cols)
src/hexmcts/analysis/aggregate.py          # aggregate_configs(df) -> per-config frame (win_rate, std, swap split, move means)
src/hexmcts/analysis/plots.py              # plot_h1/h2/h3/h4(agg, df, outdir) -> (png_path, HypothesisResult); write_summary

tests/experiments/__init__.py
tests/experiments/test_configs.py          # matrix shape, required pairings, even games_per_config
tests/experiments/test_seed.py             # derive_game_seed determinism + swap/index sensitivity
tests/experiments/test_logging.py          # CSV schema pinned (exact columns + order + SCHEMA_VERSION); append/read round-trip
tests/experiments/test_players_factory.py  # key+budget -> Player with expected name/budget; bad key raises
tests/experiments/test_sweep.py            # 2-game smoke sweep end-to-end: CSV with exact columns + 2x2 swap rows; resumable; skip path
tests/experiments/test_swap_resolution.py  # a_score / winner_key derivation units for both swap values + draw case

tests/analysis/__init__.py
tests/analysis/fixtures/results_fixture.csv # COMMITTED hand-built fixture with known answers (all 4 hypotheses)
tests/analysis/test_load.py                # load + schema validation (rejects missing/extra/reordered columns)
tests/analysis/test_aggregate.py           # win_rate=mean(a_score) (draws=0.5), draw_rate, std, per-swap breakdown, move_count means on fixture
tests/analysis/test_plots.py               # each hypothesis PASS/FAIL on fixture; plot smoke (file written, no exception)
```

Types and contracts locked by this plan (used consistently across tasks):
- `ExperimentConfig` — frozen dataclass, fields exactly: `pairing_id, player_a_key, player_b_key, wall_set, n_walls, sims_a, sims_b, games_per_config`.
- `derive_game_seed(run_seed, pairing_id, wall_set, sims_a, sims_b, game_index) -> int` (64-bit unsigned). `swap` is intentionally excluded (D9 R7): both swap orientations share one seed and wall layout.
- `make_player(key: str, sims: int) -> Player`.
- `CSV_COLUMNS: list[str]` and `SCHEMA_VERSION: int` live in `logging.py`; the exact column order is asserted by a schema test.
- `HypothesisResult` — `(hypothesis: str, statistic: float, threshold: float, passed: bool, detail: str)` namedtuple from `plots.py`.

The exact CSV column order (28 columns, asserted in Task 3) is, in order:

```
run_id, git_sha, schema_version, pairing_id, wall_set, n_walls, board_size,
game_index, swap, game_seed, player_a_key, player_b_key, sims_a, sims_b,
p1_key, winner_player, winner_key, a_score, is_draw, move_count,
a_total_move_time_s, b_total_move_time_s, a_avg_move_time_s, b_avg_move_time_s,
a_total_sims, b_total_sims, duration_s
```

(`a_score` replaced `a_won`; `is_draw` added; `schema_version` = 2. The schema test in Task 3 pins this full list verbatim.)

---

## Task 1: Package scaffolding for experiments + analysis

**Files:**
- Create: `src/hexmcts/experiments/__init__.py`
- Create: `src/hexmcts/analysis/__init__.py`
- Create: `tests/experiments/__init__.py`
- Create: `tests/analysis/__init__.py`
- Test: `tests/experiments/test_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_smoke.py
def test_packages_import():
    import hexmcts.experiments
    import hexmcts.analysis
    assert hexmcts.experiments is not None
    assert hexmcts.analysis is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments'`

- [ ] **Step 3: Create the package files**

```python
# src/hexmcts/experiments/__init__.py
"""Experiment harness: config matrix, deterministic seeding, CSV-logging sweep."""
```

```python
# src/hexmcts/analysis/__init__.py
"""Results analysis: load CSV, aggregate swap-cancelled win rates, per-hypothesis plots."""
```

```python
# tests/experiments/__init__.py
```

```python
# tests/analysis/__init__.py
```

- [ ] **Step 4: Ensure analysis deps are declared, then run the test**

Confirm `pyproject.toml` `[project.optional-dependencies]` includes the `analysis` extra (`pandas`, `matplotlib`, `seaborn`) from the engine plan, then install it:

Run: `python -m pip install -e ".[dev,analysis]"` then `python -m pytest tests/experiments/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/__init__.py src/hexmcts/analysis/__init__.py tests/experiments/__init__.py tests/analysis/__init__.py tests/experiments/test_smoke.py
git commit -m "Scaffold experiments and analysis packages"
```

---

## Task 2: ExperimentConfig dataclass + config matrix

**Files:**
- Create: `src/hexmcts/experiments/configs.py`
- Test: `tests/experiments/test_configs.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_configs.py
import pytest

from hexmcts.experiments.configs import (
    DEFAULT_GAMES_PER_CONFIG,
    PAIRINGS,
    SIMS_HIGH,
    SIMS_STANDARD,
    WALL_SETS,
    ExperimentConfig,
    build_matrix,
)


def test_wall_sets_are_abcd_0_5_10_15():
    assert WALL_SETS == {"A": 0, "B": 5, "C": 10, "D": 15}


def test_sim_budget_constants():
    assert SIMS_STANDARD == 500
    assert SIMS_HIGH == 2000
    assert DEFAULT_GAMES_PER_CONFIG == 40
    assert DEFAULT_GAMES_PER_CONFIG % 2 == 0 and DEFAULT_GAMES_PER_CONFIG >= 20


def test_experiment_config_is_frozen_with_expected_fields():
    c = ExperimentConfig(
        pairing_id="uct_vs_heuristic",
        player_a_key="uct",
        player_b_key="heuristic",
        wall_set="A",
        n_walls=0,
        sims_a=500,
        sims_b=0,
        games_per_config=40,
    )
    assert c.pairing_id == "uct_vs_heuristic"
    assert c.n_walls == 0
    with pytest.raises(Exception):
        c.n_walls = 5  # frozen


def test_build_matrix_only_emits_even_games_per_config():
    for c in build_matrix():
        assert c.games_per_config % 2 == 0


def test_build_matrix_n_walls_matches_wall_set():
    for c in build_matrix():
        assert c.n_walls == WALL_SETS[c.wall_set]


def test_matrix_contains_h1_uct_vs_heuristic_all_wall_sets():
    h1 = [c for c in build_matrix() if c.pairing_id == "uct_vs_heuristic"]
    assert {c.wall_set for c in h1} == {"A", "B", "C", "D"}
    for c in h1:
        assert c.player_a_key == "uct" and c.player_b_key == "heuristic"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == 0


def test_matrix_contains_h2_rave_vs_uct_at_500():
    h2 = [c for c in build_matrix() if c.pairing_id == "rave_vs_uct"]
    assert h2, "H2 pairing missing"
    for c in h2:
        assert c.player_a_key == "rave" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD


def test_matrix_contains_h3_uct_self_at_500_and_2000():
    h3 = [c for c in build_matrix() if c.pairing_id == "uct_budget"]
    budgets = {(c.sims_a, c.sims_b) for c in h3}
    assert (SIMS_STANDARD, SIMS_STANDARD) in budgets
    assert (SIMS_HIGH, SIMS_HIGH) in budgets
    for c in h3:
        assert c.player_a_key == "uct" and c.player_b_key == "uct"


def test_matrix_contains_h4_fixed_uct_pairing_across_walls_b_and_d():
    h4 = [c for c in build_matrix() if c.pairing_id == "uct_walls"]
    wall_sets = {c.wall_set for c in h4}
    assert "B" in wall_sets and "D" in wall_sets
    for c in h4:
        assert c.player_a_key == "uct" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_configs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments.configs'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/experiments/configs.py
"""Experiment matrix: declares pairings, wall sets, sim budgets and enumerates configs.

The matrix is built explicitly (not implicitly) so the exact set of runs is reviewable in
code and reproduced verbatim from the CSV. Each row maps to HexConfig(size=9, n_walls=...).
"""
from __future__ import annotations

from dataclasses import dataclass

# Wall sets fixed by architecture D5 / design: A/B/C/D = 0/5/10/15 walls on a 9x9 board.
WALL_SETS: dict[str, int] = {"A": 0, "B": 5, "C": 10, "D": 15}
BOARD_SIZE = 9

# Sim-budget constants (PRODUCT tunables, D9 R6). H1/H2 at 500; H3 compares 500 vs 2000.
SIMS_STANDARD = 500
SIMS_HIGH = 2000

# Rule-based heuristic player runs no simulations.
SIMS_NONE = 0

# games_per_config: >= 20 (spec), even (swap balance), default 40 (D9 R6).
DEFAULT_GAMES_PER_CONFIG = 40

# Explicit pairing declarations. Each tuple is (pairing_id, a_key, b_key).
PAIRINGS: dict[str, tuple[str, str]] = {
    "uct_vs_heuristic": ("uct", "heuristic"),  # H1
    "rave_vs_uct": ("rave", "uct"),            # H2
    "uct_budget": ("uct", "uct"),              # H3 (budget delta is the only variable)
    "uct_walls": ("uct", "uct"),               # H4 (walls are the only variable)
}


@dataclass(frozen=True)
class ExperimentConfig:
    pairing_id: str        # e.g. "uct_vs_heuristic"
    player_a_key: str      # "uct" | "rave" | "uct_heur" | "heuristic"
    player_b_key: str
    wall_set: str          # "A" | "B" | "C" | "D"
    n_walls: int           # 0 | 5 | 10 | 15  (board size fixed 9)
    sims_a: int            # sim budget per move for player A (0 for rule-based)
    sims_b: int
    games_per_config: int  # >= 20, even (swap balance)

    def __post_init__(self) -> None:
        if self.games_per_config < 20:
            raise ValueError(f"games_per_config must be >= 20, got {self.games_per_config}")
        if self.games_per_config % 2 != 0:
            raise ValueError(
                f"games_per_config must be even for swap balance, got {self.games_per_config}"
            )
        if self.wall_set not in WALL_SETS:
            raise ValueError(f"unknown wall_set {self.wall_set!r}")
        if self.n_walls != WALL_SETS[self.wall_set]:
            raise ValueError(
                f"n_walls {self.n_walls} does not match wall_set {self.wall_set}"
            )


def _config(
    pairing_id: str,
    wall_set: str,
    sims_a: int,
    sims_b: int,
    games_per_config: int,
) -> ExperimentConfig:
    a_key, b_key = PAIRINGS[pairing_id]
    return ExperimentConfig(
        pairing_id=pairing_id,
        player_a_key=a_key,
        player_b_key=b_key,
        wall_set=wall_set,
        n_walls=WALL_SETS[wall_set],
        sims_a=sims_a,
        sims_b=sims_b,
        games_per_config=games_per_config,
    )


def build_matrix(games_per_config: int = DEFAULT_GAMES_PER_CONFIG) -> list[ExperimentConfig]:
    """Enumerate the full experiment matrix covering hypotheses H1-H4."""
    configs: list[ExperimentConfig] = []

    # H1: UCT vs heuristic, all wall sets, UCT at 500 sims, heuristic at 0.
    for wall_set in WALL_SETS:
        configs.append(_config("uct_vs_heuristic", wall_set, SIMS_STANDARD, SIMS_NONE, games_per_config))

    # H2: RAVE vs UCT, both at 500 sims, wall set A (open board isolates the algorithm delta).
    configs.append(_config("rave_vs_uct", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))

    # H3: UCT self-pairing, wall set A, at 500 vs 2000 sims (budget is the only variable).
    configs.append(_config("uct_budget", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))
    configs.append(_config("uct_budget", "A", SIMS_HIGH, SIMS_HIGH, games_per_config))

    # H4: fixed UCT pairing at 500 sims across wall sets A->D (B vs D carry the headline delta).
    for wall_set in WALL_SETS:
        configs.append(_config("uct_walls", wall_set, SIMS_STANDARD, SIMS_STANDARD, games_per_config))

    return configs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_configs.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/configs.py tests/experiments/test_configs.py
git commit -m "Add experiment config matrix for H1-H4"
```

---

## Task 3: logging.py — CSV schema, deterministic seed, append/read helpers

**Files:**
- Create: `src/hexmcts/experiments/logging.py`
- Test: `tests/experiments/test_logging.py`

This task owns the **exact CSV column list/order** (from the design doc's table) and the `SCHEMA_VERSION`. The schema test pins both.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_logging.py
import csv

from hexmcts.experiments.logging import (
    CSV_COLUMNS,
    SCHEMA_VERSION,
    append_rows,
    existing_row_keys,
    read_rows,
    row_key,
)

EXPECTED_COLUMNS = [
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
    "winner_player",   # 1 or 2; 0 = draw sentinel
    "winner_key",      # player key of winner, or "draw"
    "a_score",         # A's score: 1 win, 0.5 draw, 0 loss
    "is_draw",         # 1 if the game was a draw, else 0
    "move_count",
    "a_total_move_time_s",
    "b_total_move_time_s",
    "a_avg_move_time_s",
    "b_avg_move_time_s",
    "a_total_sims",
    "b_total_sims",
    "duration_s",
]


def test_csv_columns_pinned_exactly():
    # Any change to the schema MUST bump SCHEMA_VERSION and update this test.
    assert CSV_COLUMNS == EXPECTED_COLUMNS


def test_schema_version_is_two():
    assert SCHEMA_VERSION == 2


def _sample_row(**overrides):
    row = {
        "run_id": "run-1",
        "git_sha": "abc123",
        "schema_version": SCHEMA_VERSION,
        "pairing_id": "uct_vs_heuristic",
        "wall_set": "A",
        "n_walls": 0,
        "board_size": 9,
        "game_index": 0,
        "swap": 0,
        "game_seed": 1234567890,
        "player_a_key": "uct",
        "player_b_key": "heuristic",
        "sims_a": 500,
        "sims_b": 0,
        "p1_key": "uct",
        "winner_player": 1,
        "winner_key": "uct",
        "a_score": 1,
        "is_draw": 0,
        "move_count": 41,
        "a_total_move_time_s": 1.5,
        "b_total_move_time_s": 0.2,
        "a_avg_move_time_s": 0.07,
        "b_avg_move_time_s": 0.01,
        "a_total_sims": 10000,
        "b_total_sims": 0,
        "duration_s": 1.8,
    }
    row.update(overrides)
    return row


def test_append_creates_header_then_round_trips(tmp_path):
    path = tmp_path / "out.csv"
    append_rows(path, [_sample_row()])
    append_rows(path, [_sample_row(game_index=1, swap=1)])

    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        data_rows = list(reader)
    assert header == CSV_COLUMNS  # exact order, written once
    assert len(data_rows) == 2

    parsed = read_rows(path)
    assert len(parsed) == 2
    assert parsed[0]["pairing_id"] == "uct_vs_heuristic"


def test_existing_row_keys_dedupes_on_run_config_index_swap(tmp_path):
    path = tmp_path / "out.csv"
    r0 = _sample_row()
    r1 = _sample_row(game_index=1, swap=1)
    append_rows(path, [r0, r1])
    keys = existing_row_keys(path)
    assert row_key(r0) in keys
    assert row_key(r1) in keys
    # row_key is (run_id, pairing_id, wall_set, sims_a, sims_b, game_index, swap)
    assert row_key(r0) == ("run-1", "uct_vs_heuristic", "A", 500, 0, 0, 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_logging.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments.logging'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/experiments/logging.py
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

# Exact column order (28 columns). The schema test pins this verbatim.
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
    "winner_player",   # 1 or 2; 0 = draw sentinel
    "winner_key",      # player key of winner, or "draw"
    "a_score",         # A's score: 1 win, 0.5 draw, 0 loss
    "is_draw",         # 1 if the game was a draw, else 0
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_logging.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/logging.py tests/experiments/test_logging.py
git commit -m "Add CSV schema, seed derivation, and resumable append helpers"
```

---

## Task 4: Seed determinism tests

**Files:**
- Test: `tests/experiments/test_seed.py`

(No new production code; this task locks the `derive_game_seed` contract from Task 3.)

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_seed.py
from hexmcts.experiments.logging import derive_game_seed


def test_same_inputs_same_seed():
    a = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    b = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    assert a == b


def test_seed_is_64_bit_nonnegative_int():
    s = derive_game_seed(1, "p", "A", 1, 1, 0)
    assert isinstance(s, int)
    assert 0 <= s < (1 << 64)


def test_seed_does_not_depend_on_swap():
    # D9 R7: swap is NOT a seed input — both orientations of a logical game share a seed
    # (and therefore the identical wall layout). derive_game_seed has no swap parameter;
    # the sweep computes one seed per (config, game_index) and reuses it for swap 0 and 1.
    import inspect
    assert "swap" not in inspect.signature(derive_game_seed).parameters


def test_game_index_changes_seed():
    s0 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    s1 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 4)
    assert s0 != s1


def test_run_seed_changes_seed():
    s0 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    s1 = derive_game_seed(43, "uct_vs_heuristic", "A", 500, 0, 3)
    assert s0 != s1


def test_config_fields_change_seed():
    base = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    assert base != derive_game_seed(42, "rave_vs_uct", "A", 500, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "B", 500, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "A", 2000, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "A", 500, 1, 3)
```

- [ ] **Step 2: Run test to verify behavior**

Run: `python -m pytest tests/experiments/test_seed.py -v`
Expected: PASS (6 tests) — `derive_game_seed` already exists from Task 3. If any FAIL, fix `derive_game_seed`.

- [ ] **Step 3: Commit**

```bash
git add tests/experiments/test_seed.py
git commit -m "Pin game-seed determinism and input sensitivity"
```

---

## Task 5: players_factory.py

**Files:**
- Create: `src/hexmcts/experiments/players_factory.py`
- Test: `tests/experiments/test_players_factory.py`

The factory centralizes how the four player keys map to constructed `Player`s. It depends only on the `hexmcts.players` public surface (sub-projects 3/4).

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_players_factory.py
import pytest

from hexmcts.experiments.players_factory import PLAYER_KEYS, make_player


def test_player_keys_are_the_four_expected():
    assert set(PLAYER_KEYS) == {"uct", "rave", "uct_heur", "heuristic"}


def test_make_uct_player_has_choose_move_and_reset():
    p = make_player("uct", 500)
    assert hasattr(p, "choose_move")
    assert hasattr(p, "reset")
    assert isinstance(p.name, str)


def test_make_heuristic_ignores_sims_and_builds():
    p = make_player("heuristic", 0)
    assert hasattr(p, "choose_move")


def test_make_rave_and_uct_heur_build():
    assert make_player("rave", 500) is not None
    assert make_player("uct_heur", 500) is not None


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        make_player("does_not_exist", 500)


def test_two_calls_return_independent_objects():
    a = make_player("uct", 500)
    b = make_player("uct", 500)
    assert a is not b
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_players_factory.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments.players_factory'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/experiments/players_factory.py
"""Map a player key + sim budget to a constructed Player.

Centralizes player construction so config rows stay declarative. Depends only on the
hexmcts.players public surface (sub-projects 3/4): UCTPlayer, HeuristicPlayer, RavePlayer,
HeuristicSimUCTPlayer. The rule-based heuristic ignores the sim budget.
"""
from __future__ import annotations

from hexmcts.players import (
    HeuristicPlayer,
    HeuristicSimUCTPlayer,
    Player,
    RavePlayer,
    UCTPlayer,
)

PLAYER_KEYS = ("uct", "rave", "uct_heur", "heuristic")


def make_player(key: str, sims: int) -> Player:
    """Construct the Player for a config key at the given per-move simulation budget."""
    if key == "uct":
        return UCTPlayer(simulations=sims)
    if key == "rave":
        return RavePlayer(simulations=sims)
    if key == "uct_heur":
        return HeuristicSimUCTPlayer(simulations=sims)
    if key == "heuristic":
        return HeuristicPlayer()  # rule-based: no simulations
    raise ValueError(f"unknown player key {key!r}; expected one of {PLAYER_KEYS}")
```

> **Implementer note:** the exact class names re-exported by `hexmcts.players` are owned by sub-projects 3/4. If the RAVE / heuristic-sim classes are named differently there (e.g. `RAVEPlayer`, `HeuristicRolloutUCTPlayer`), adjust the imports and constructor calls in this one file to match the actual exports — do not change the four `PLAYER_KEYS` or the `make_player` signature.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_players_factory.py -v`
Expected: PASS (6 tests). If the `hexmcts.players` class names differ, fix the imports per the note, then re-run.

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/players_factory.py tests/experiments/test_players_factory.py
git commit -m "Add players factory mapping key+budget to Player"
```

---

## Task 6: Color-swap resolution helpers (a_score / winner_key / is_draw)

**Files:**
- Create: `src/hexmcts/experiments/sweep.py` (helpers first; the loop is added in Task 7)
- Test: `tests/experiments/test_swap_resolution.py`

The swap resolution turns the engine's `winner_player` (color 1/2, or `None` on draw) into A/B semantics:
- `swap=0`: A played color 1, B played color 2. `p1_key = A`.
- `swap=1`: A played color 2, B played color 1. `p1_key = B`.
- `a_score = 1` if A's color won, `0.5` if draw, `0` if B won. `winner_key` = the key of the winning player, or `"draw"`.
- On a draw: `winner_player = 0` (sentinel), `winner_key = "draw"`, `a_score = 0.5`, `is_draw = 1`.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_swap_resolution.py
from hexmcts.experiments.configs import ExperimentConfig
from hexmcts.experiments.sweep import resolve_swap

CFG = ExperimentConfig(
    pairing_id="uct_vs_heuristic",
    player_a_key="uct",
    player_b_key="heuristic",
    wall_set="A",
    n_walls=0,
    sims_a=500,
    sims_b=0,
    games_per_config=40,
)


def test_swap0_a_is_p1_a_wins_when_color1_wins():
    res = resolve_swap(CFG, swap=0, winner_player=1)
    assert res.p1_key == "uct"
    assert res.winner_key == "uct"
    assert res.a_score == 1
    assert res.is_draw == 0


def test_swap0_b_wins_when_color2_wins():
    res = resolve_swap(CFG, swap=0, winner_player=2)
    assert res.p1_key == "uct"
    assert res.winner_key == "heuristic"
    assert res.a_score == 0
    assert res.is_draw == 0


def test_swap1_a_is_p2_a_wins_when_color2_wins():
    res = resolve_swap(CFG, swap=1, winner_player=2)
    assert res.p1_key == "heuristic"  # B moved first when swapped
    assert res.winner_key == "uct"    # A played color 2 and color 2 won
    assert res.a_score == 1
    assert res.is_draw == 0


def test_swap1_b_wins_when_color1_wins():
    res = resolve_swap(CFG, swap=1, winner_player=1)
    assert res.p1_key == "heuristic"
    assert res.winner_key == "heuristic"
    assert res.a_score == 0
    assert res.is_draw == 0


def test_draw_scores_half_for_each_side():
    # winner_player=None signals a draw (R8).
    res = resolve_swap(CFG, swap=0, winner_player=None)
    assert res.p1_key == "uct"
    assert res.winner_key == "draw"
    assert res.a_score == 0.5
    assert res.is_draw == 1


def test_draw_score_same_regardless_of_swap():
    # Both swap orientations of a draw must yield a_score=0.5.
    res0 = resolve_swap(CFG, swap=0, winner_player=None)
    res1 = resolve_swap(CFG, swap=1, winner_player=None)
    assert res0.a_score == 0.5
    assert res1.a_score == 0.5
    assert res0.winner_key == "draw"
    assert res1.winner_key == "draw"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_swap_resolution.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments.sweep'`

- [ ] **Step 3: Write the implementation (helpers only)**

```python
# src/hexmcts/experiments/sweep.py
"""Sweep loop + swap-resolution helpers.

The harness orchestrates only: it derives seeds, calls the sub-project-3 runner, resolves
A/B semantics from the engine's color-1/2 winner, derives per-player totals/means from the
MoveRecord list (D9 R4), and appends one CSV row per game. Resumable; BoardGenerationError
is caught and recorded as a skipped seed (rare safety net, D9 R5).
"""
from __future__ import annotations

from dataclasses import dataclass

from .configs import ExperimentConfig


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
    a_score = 1.0 if winner_key == config.player_a_key else 0.0
    return SwapResolution(p1_key=p1_key, winner_key=winner_key, a_score=a_score, is_draw=0)
```

> **Edge note (self-pairing H3/H4):** when `player_a_key == player_b_key` (e.g. `uct` vs `uct`), `winner_key` is the shared key for either color, and `a_score` is decided purely by color: `a_score = 1` iff (A's color == winning color), `0.5` on a draw, `0` otherwise. Because the same `game_index` is played at both `swap=0` and `swap=1` over the identical wall layout, `mean(a_score)` still cancels first-move advantage. The implementation above already produces this correctly — no special case needed.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_swap_resolution.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/sweep.py tests/experiments/test_swap_resolution.py
git commit -m "Add color-swap A/B resolution helper"
```

---

## Task 7: sweep.py — the full sweep loop (resumable, skip-and-record)

**Files:**
- Modify: `src/hexmcts/experiments/sweep.py`
- Modify: `src/hexmcts/experiments/__init__.py`
- Test: `tests/experiments/test_sweep.py`

The loop: for each config, for `game_index in range(games_per_config // 2)`, for `swap in (0, 1)`: derive seed, skip if already logged, build `HexConfig(size=9, n_walls=...)`, build the two players via the factory, seat them by swap, call `play_game`, derive per-player totals/means from `GameResult.moves`, resolve swap, append one row. `BoardGenerationError` is caught, recorded to a skips list, and that seed is skipped (never silently retried). `games_per_config` must be even (already enforced by `ExperimentConfig`, re-asserted here).

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_sweep.py
import csv

import numpy as np

from hexmcts.engine import GameState, HexConfig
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_sweep.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_sweep'`

- [ ] **Step 3: Write the implementation (append loop + summary to sweep.py)**

```python
# src/hexmcts/experiments/sweep.py  (append below the swap-resolution helpers)
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hexmcts.engine import BoardGenerationError, GameState, HexConfig

from .logging import (
    SCHEMA_VERSION,
    append_rows,
    derive_game_seed,
    existing_row_keys,
    row_key,
)
from .players_factory import make_player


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
    a_total_t, a_avg_t, a_sims = _per_player_stats(result.moves, 1 if swap == 0 else 2)
    b_total_t, b_avg_t, b_sims = _per_player_stats(result.moves, 2 if swap == 0 else 1)
    # winner_player CSV value: 0 = draw sentinel, 1 or 2 otherwise.
    winner_player_csv = 0 if winner_player_raw is None else int(winner_player_raw)
    return {
        "run_id": run_id,
        "git_sha": git_sha,
        "schema_version": SCHEMA_VERSION,
        "pairing_id": config.pairing_id,
        "wall_set": config.wall_set,
        "n_walls": config.n_walls,
        "board_size": GameState_board_size(config),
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


def GameState_board_size(config: ExperimentConfig) -> int:
    # Board size is fixed at 9 (architecture D3); recorded for CSV completeness.
    return 9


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

                hex_config = HexConfig(size=9, n_walls=config.n_walls)
                try:
                    # Probe board generation up front so the skip is recorded cleanly.
                    GameState.new_game(hex_config, seed)
                except BoardGenerationError:
                    summary.games_skipped += 1
                    summary.skipped_seeds.append(seed)
                    continue

                player_a = make_player(config.player_a_key, config.sims_a)
                player_b = make_player(config.player_b_key, config.sims_b)
                # swap=0: A is color 1. swap=1: A is color 2 (B seated as color 1).
                p1, p2 = (player_a, player_b) if swap == 0 else (player_b, player_a)

                start = time.perf_counter()
                result = play_game(p1, p2, hex_config, seed, swap=False)
                _ = start  # duration comes from result.total_seconds (recorded by runner)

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
```

Add the runner import at the top of `sweep.py` (with the other `hexmcts` imports):

```python
from hexmcts.players import play_game
```

> **Important seating detail:** we seat A/B into color 1/2 ourselves via `(p1, p2)` and always call `play_game(..., swap=False)`. We do **not** also pass the runner's own `swap=True`, or the two swap mechanisms would cancel. The harness's `swap` column reflects *our* seating choice; the engine sees color 1 = `p1`. `resolve_swap` and `_per_player_stats` both interpret `swap` the same way (color 1 = A when `swap=0`, color 1 = B when `swap=1`).

- [ ] **Step 4: Wire `run_sweep` into the package exports**

```python
# src/hexmcts/experiments/__init__.py
"""Experiment harness: config matrix, deterministic seeding, CSV-logging sweep."""
from .configs import ExperimentConfig, build_matrix
from .logging import CSV_COLUMNS, SCHEMA_VERSION, derive_game_seed
from .sweep import SweepSummary, run_sweep

__all__ = [
    "ExperimentConfig",
    "build_matrix",
    "CSV_COLUMNS",
    "SCHEMA_VERSION",
    "derive_game_seed",
    "SweepSummary",
    "run_sweep",
]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_sweep.py -v`
Expected: PASS (4 tests). The smoke sweep runs UCT at 10 sims vs heuristic over 4 games — fast enough for CI.

- [ ] **Step 6: Commit**

```bash
git add src/hexmcts/experiments/sweep.py src/hexmcts/experiments/__init__.py tests/experiments/test_sweep.py
git commit -m "Add resumable sweep loop with skip-and-record"
```

---

## Task 8: analysis/load.py — load + schema validation

**Files:**
- Create: `src/hexmcts/analysis/load.py`
- Test: `tests/analysis/test_load.py`
- Create: `tests/analysis/fixtures/results_fixture.csv` (committed; reused by Tasks 9 & 10)

The fixture is hand-built with known answers covering all four hypotheses. It is the single source of truth for the aggregate/plot tests.

- [ ] **Step 1: Create the committed fixture CSV**

Create `tests/analysis/fixtures/results_fixture.csv` with this exact content. It encodes deliberate, known-answer outcomes (see comments below the block — do not put comments in the CSV itself):

```
run_id,git_sha,schema_version,pairing_id,wall_set,n_walls,board_size,game_index,swap,game_seed,player_a_key,player_b_key,sims_a,sims_b,p1_key,winner_player,winner_key,a_score,is_draw,move_count,a_total_move_time_s,b_total_move_time_s,a_avg_move_time_s,b_avg_move_time_s,a_total_sims,b_total_sims,duration_s
fix,sha,2,uct_vs_heuristic,A,0,9,0,0,1,uct,heuristic,500,0,uct,1,uct,1,0,40,2.0,0.4,0.10,0.02,10000,0,2.4
fix,sha,2,uct_vs_heuristic,A,0,9,0,1,2,uct,heuristic,500,0,heuristic,2,uct,1,0,42,2.1,0.4,0.10,0.02,10500,0,2.5
fix,sha,2,uct_vs_heuristic,A,0,9,1,0,3,uct,heuristic,500,0,uct,1,uct,1,0,38,2.0,0.4,0.10,0.02,9500,0,2.4
fix,sha,2,uct_vs_heuristic,A,0,9,1,1,4,uct,heuristic,500,0,heuristic,1,heuristic,0,0,44,2.2,0.4,0.10,0.02,11000,0,2.6
fix,sha,2,rave_vs_uct,A,0,9,0,0,5,rave,uct,500,500,rave,1,rave,1,0,40,1.5,1.5,0.07,0.07,10000,10000,3.0
fix,sha,2,rave_vs_uct,A,0,9,0,1,6,rave,uct,500,500,uct,2,rave,1,0,40,1.5,1.5,0.07,0.07,10000,10000,3.0
fix,sha,2,rave_vs_uct,A,0,9,1,0,7,rave,uct,500,500,rave,2,uct,0,0,40,1.5,1.5,0.07,0.07,10000,10000,3.0
fix,sha,2,rave_vs_uct,A,0,9,1,1,8,rave,uct,500,500,uct,2,rave,1,0,40,1.5,1.5,0.07,0.07,10000,10000,3.0
fix,sha,2,uct_budget,A,0,9,0,0,9,uct,uct,500,500,uct,1,uct,1,0,40,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_budget,A,0,9,0,1,10,uct,uct,500,500,uct,2,uct,0,0,40,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_budget,A,0,9,1,0,11,uct,uct,500,500,uct,2,uct,0,0,40,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_budget,A,0,9,1,1,12,uct,uct,500,500,uct,1,uct,1,0,40,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_budget,A,0,9,2,0,13,uct,uct,2000,2000,uct,1,uct,1,0,40,4.0,4.0,0.20,0.20,40000,40000,8.0
fix,sha,2,uct_budget,A,0,9,2,1,14,uct,uct,2000,2000,uct,1,uct,0,0,40,4.0,4.0,0.20,0.20,40000,40000,8.0
fix,sha,2,uct_budget,A,0,9,3,0,15,uct,uct,2000,2000,uct,1,uct,1,0,40,4.0,4.0,0.20,0.20,40000,40000,8.0
fix,sha,2,uct_budget,A,0,9,3,1,16,uct,uct,2000,2000,uct,2,uct,1,0,40,4.0,4.0,0.20,0.20,40000,40000,8.0
fix,sha,2,uct_walls,B,5,9,0,0,17,uct,uct,500,500,uct,1,uct,1,0,50,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,B,5,9,0,1,18,uct,uct,500,500,uct,2,uct,1,0,50,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,B,5,9,1,0,19,uct,uct,500,500,uct,1,uct,1,0,50,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,B,5,9,1,1,20,uct,uct,500,500,uct,1,uct,0,0,50,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,D,15,9,0,0,21,uct,uct,500,500,uct,2,uct,0,0,30,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,D,15,9,0,1,22,uct,uct,500,500,uct,2,uct,1,0,30,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,D,15,9,1,0,23,uct,uct,500,500,uct,2,uct,0,0,30,1.0,1.0,0.05,0.05,10000,10000,2.0
fix,sha,2,uct_walls,D,15,9,1,1,24,uct,uct,500,500,uct,0,draw,0.5,1,30,1.0,1.0,0.05,0.05,10000,10000,2.0
```

Known answers encoded in this fixture (used by Tasks 9 & 10):
- **H1** `uct_vs_heuristic` (wall set A): 4 rows, `a_score = [1,1,1,0]` -> `win_rate_A = 0.75 >= 0.60`, `draw_rate = 0.0` -> **PASS**.
- **H2** `rave_vs_uct`: `a_score = [1,1,0,1]` -> `win_rate_A = 0.75 >= 0.55` -> **PASS**.
- **H3** `uct_budget`: at 500 sims `a_score = [1,0,0,1]` -> 0.50; at 2000 sims `a_score = [1,0,1,1]` -> 0.75. Δ = 0.25 >= 0.10. `a_avg_move_time_s` 0.05 -> 0.20 ratio = 4.0 >= 2.0 -> **PASS** (both panels).
- **H4** `uct_walls`: B `a_score=[1,1,1,0]` -> 0.75; D `a_score=[0,1,0,0.5]` -> mean(1.5/4) = 0.375. |Δ(B->D)| = 0.375 >= 0.10. mean `move_count` B = 50, D = 30 -> drop = (50-30)/50 = 0.40 >= 0.10 -> **PASS** (both panels). Draw row: game_seed=24, winner_player=0, winner_key="draw", a_score=0.5, is_draw=1.

- [ ] **Step 2: Write the failing test**

```python
# tests/analysis/test_load.py
from pathlib import Path

import pytest

from hexmcts.analysis.load import load_results
from hexmcts.experiments.logging import CSV_COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def test_load_returns_all_rows_with_expected_columns():
    df = load_results(FIXTURE)
    assert len(df) == 24
    for col in CSV_COLUMNS:
        assert col in df.columns


def test_load_types_numeric_columns():
    df = load_results(FIXTURE)
    assert df["a_score"].dtype.kind == "f"      # 0, 0.5, or 1 — stored as float
    assert df["is_draw"].dtype.kind in ("i", "u")
    assert df["move_count"].dtype.kind in ("i", "u")
    assert df["a_avg_move_time_s"].dtype.kind == "f"


def test_load_rejects_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    # Header missing 'a_score'.
    cols = [c for c in CSV_COLUMNS if c != "a_score"]
    bad.write_text(",".join(cols) + "\n")
    with pytest.raises(ValueError, match="schema"):
        load_results(bad)


def test_load_rejects_reordered_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    reordered = CSV_COLUMNS[::-1]
    bad.write_text(",".join(reordered) + "\n")
    with pytest.raises(ValueError, match="schema"):
        load_results(bad)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/analysis/test_load.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.analysis.load'`

- [ ] **Step 4: Write the implementation**

```python
# src/hexmcts/analysis/load.py
"""Load the results CSV into a typed pandas DataFrame and validate the schema."""
from __future__ import annotations

import os

import pandas as pd

from hexmcts.experiments.logging import CSV_COLUMNS

_INT_COLUMNS = (
    "schema_version",
    "n_walls",
    "board_size",
    "game_index",
    "swap",
    "game_seed",
    "sims_a",
    "sims_b",
    "winner_player",
    "is_draw",
    "move_count",
    "a_total_sims",
    "b_total_sims",
)
_FLOAT_COLUMNS = (
    "a_score",          # 0, 0.5, or 1 (draw = 0.5)
    "a_total_move_time_s",
    "b_total_move_time_s",
    "a_avg_move_time_s",
    "b_avg_move_time_s",
    "duration_s",
)


def load_results(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the CSV, asserting the column list + order match the pinned schema."""
    df = pd.read_csv(path)
    if list(df.columns) != CSV_COLUMNS:
        raise ValueError(
            f"CSV schema mismatch: expected columns {CSV_COLUMNS}, got {list(df.columns)}"
        )
    for col in _INT_COLUMNS:
        df[col] = df[col].astype("int64")
    for col in _FLOAT_COLUMNS:
        df[col] = df[col].astype("float64")
    return df
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/analysis/test_load.py -v`
Expected: PASS (4 tests)

- [ ] **Step 6: Commit**

```bash
git add src/hexmcts/analysis/load.py tests/analysis/test_load.py tests/analysis/fixtures/results_fixture.csv
git commit -m "Add results loader with schema validation and fixture CSV"
```

---

## Task 9: analysis/aggregate.py — swap-cancelled win rate, std, per-swap, move means

**Files:**
- Create: `src/hexmcts/analysis/aggregate.py`
- Test: `tests/analysis/test_aggregate.py`

A config is identified by `(pairing_id, wall_set, sims_a, sims_b)` (the dimensions that vary across the matrix). `win_rate_A = mean(a_score)` over all rows of the config (both swap values; draws contribute 0.5); `a_score_std` / `move_count_std` are population std; `draw_rate = mean(is_draw)` per config; per-swap breakdown is `a_score` grouped by `swap`; timing/sim means use the per-row means.

- [ ] **Step 1: Write the failing test**

```python
# tests/analysis/test_aggregate.py
from pathlib import Path

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def _row(agg, **filt):
    sub = agg
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    assert len(sub) == 1, f"expected exactly one row for {filt}, got {len(sub)}"
    return sub.iloc[0]


def test_win_rate_is_mean_a_score():
    agg = aggregate_configs(load_results(FIXTURE))
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    assert h1["win_rate_A"] == 0.75   # a_score=[1,1,1,0], draws contribute 0.5
    assert h1["n_games"] == 4


def test_h2_win_rate():
    agg = aggregate_configs(load_results(FIXTURE))
    h2 = _row(agg, pairing_id="rave_vs_uct", wall_set="A")
    assert h2["win_rate_A"] == 0.75   # a_score=[1,1,0,1]


def test_per_swap_breakdown_present():
    agg = aggregate_configs(load_results(FIXTURE))
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    # swap=0 rows a_score=[1,1] -> 1.0 ; swap=1 rows a_score=[1,0] -> 0.5
    assert h1["win_rate_A_swap0"] == 1.0
    assert h1["win_rate_A_swap1"] == 0.5


def test_budget_configs_distinguished_by_sims():
    agg = aggregate_configs(load_results(FIXTURE))
    low = _row(agg, pairing_id="uct_budget", sims_a=500)
    high = _row(agg, pairing_id="uct_budget", sims_a=2000)
    assert low["win_rate_A"] == 0.50    # a_score=[1,0,0,1]
    assert high["win_rate_A"] == 0.75   # a_score=[1,0,1,1]
    assert low["avg_a_move_time_s"] == 0.05
    assert high["avg_a_move_time_s"] == 0.20


def test_draw_rate_reported_per_config():
    agg = aggregate_configs(load_results(FIXTURE))
    # uct_walls D has one drawn row out of four -> draw_rate = 0.25
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert abs(d["draw_rate"] - 0.25) < 1e-9
    # H1 has no draws -> draw_rate = 0
    h1 = _row(agg, pairing_id="uct_vs_heuristic", wall_set="A")
    assert h1["draw_rate"] == 0.0


def test_move_count_mean_per_wall_set():
    agg = aggregate_configs(load_results(FIXTURE))
    b = _row(agg, pairing_id="uct_walls", wall_set="B")
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert b["mean_move_count"] == 50.0
    assert d["mean_move_count"] == 30.0


def test_h4_d_win_rate_accounts_for_draw():
    # D a_score=[0,1,0,0.5] -> mean=0.375
    agg = aggregate_configs(load_results(FIXTURE))
    d = _row(agg, pairing_id="uct_walls", wall_set="D")
    assert abs(d["win_rate_A"] - 0.375) < 1e-9


def test_std_columns_exist_and_are_nonnegative():
    agg = aggregate_configs(load_results(FIXTURE))
    assert (agg["a_score_std"] >= 0).all()
    assert (agg["move_count_std"] >= 0).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/analysis/test_aggregate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.analysis.aggregate'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/analysis/aggregate.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/analysis/test_aggregate.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/analysis/aggregate.py tests/analysis/test_aggregate.py
git commit -m "Add per-config aggregation with swap-cancelled win rate"
```

---

## Task 10: analysis/plots.py — one function per hypothesis (PNG + PASS/FAIL)

**Files:**
- Create: `src/hexmcts/analysis/plots.py`
- Modify: `src/hexmcts/analysis/__init__.py`
- Test: `tests/analysis/test_plots.py`

Each hypothesis function consumes the aggregate frame (and the raw `df` where per-row detail is needed), writes a PNG to `outdir`, and returns a `HypothesisResult` carrying the measured statistic, threshold, and PASS/FAIL. `write_summary` collects them into `results/summary.csv` and prints the PASS/FAIL lines.

- [ ] **Step 1: Write the failing test**

```python
# tests/analysis/test_plots.py
from pathlib import Path

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results
from hexmcts.analysis.plots import (
    HypothesisResult,
    plot_h1,
    plot_h2,
    plot_h3,
    plot_h4,
    write_summary,
)

FIXTURE = Path(__file__).parent / "fixtures" / "results_fixture.csv"


def _agg():
    return aggregate_configs(load_results(FIXTURE))


def test_h1_passes_and_writes_png(tmp_path):
    png, res = plot_h1(_agg(), tmp_path)
    assert isinstance(res, HypothesisResult)
    assert res.passed is True
    assert abs(res.statistic - 0.75) < 1e-9
    assert res.threshold == 0.60
    assert Path(png).exists() and Path(png).stat().st_size > 0


def test_h2_passes_and_writes_png(tmp_path):
    png, res = plot_h2(_agg(), tmp_path)
    assert res.passed is True
    assert abs(res.statistic - 0.75) < 1e-9
    assert res.threshold == 0.55
    assert Path(png).exists()


def test_h3_passes_both_panels(tmp_path):
    png, res = plot_h3(_agg(), tmp_path)
    assert res.passed is True   # win-rate delta 0.25 >= 0.10 AND time ratio 4.0 >= 2.0
    assert Path(png).exists()


def test_h4_passes_both_panels(tmp_path):
    png, res = plot_h4(_agg(), tmp_path)
    assert res.passed is True   # |win-rate delta| 0.50 >= 0.10 AND move drop 0.40 >= 0.10
    assert Path(png).exists()


def test_write_summary_writes_csv_with_all_hypotheses(tmp_path):
    agg = _agg()
    results = [
        plot_h1(agg, tmp_path)[1],
        plot_h2(agg, tmp_path)[1],
        plot_h3(agg, tmp_path)[1],
        plot_h4(agg, tmp_path)[1],
    ]
    summary_path = write_summary(results, tmp_path)
    assert Path(summary_path).exists()
    text = Path(summary_path).read_text()
    for h in ("H1", "H2", "H3", "H4"):
        assert h in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/analysis/test_plots.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.analysis.plots'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/analysis/plots.py
"""One plot function per hypothesis: writes a PNG and returns a PASS/FAIL HypothesisResult.

matplotlib uses the non-interactive Agg backend (set before pyplot import) so plotting works
headless in CI. Thresholds come straight from the design doc:
  H1: UCT win_rate_A >= 0.60 vs heuristic.
  H2: RAVE win_rate_A >= 0.55 vs UCT at 500 sims.
  H3: sims 500->2000 raises win-rate by >= 0.10 AND >= 2x avg move time.
  H4: walls 5->15 shift win-rate by >= 0.10 AND shorten game by >= 10%.

Draw handling (R8): win_rate_A = mean(a_score); draws contribute 0.5 to the rate rather than
being omitted or counted as losses. draw_rate (mean(is_draw) per config) is shown in the plot
subtitle where relevant (especially H4 at wall set D where draws are most likely at ~15 walls).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme()


class HypothesisResult(NamedTuple):
    hypothesis: str
    statistic: float
    threshold: float
    passed: bool
    detail: str


def _one(agg: pd.DataFrame, **filt) -> pd.Series:
    sub = agg
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    if len(sub) != 1:
        raise ValueError(f"expected exactly one config row for {filt}, got {len(sub)}")
    return sub.iloc[0]


def _save(fig, outdir: str | os.PathLike[str], name: str) -> str:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_h1(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    rows = agg[agg["pairing_id"] == "uct_vs_heuristic"].sort_values("wall_set")
    overall = float(rows["win_rate_A"].mean())
    threshold = 0.60
    passed = overall >= threshold
    # win_rate_A = mean(a_score); draws count as 0.5.
    draw_info = f"  draw_rate: {rows.set_index('wall_set')['draw_rate'].to_dict()}"

    fig, ax = plt.subplots()
    ax.bar(rows["wall_set"], rows["win_rate_A"], color="steelblue")
    ax.axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} target")
    ax.set_ylim(0, 1)
    ax.set_xlabel("wall set")
    ax.set_ylabel("UCT win rate vs heuristic (draws=0.5)")
    ax.set_title("H1: UCT vs heuristic")
    ax.legend()
    path = _save(fig, outdir, "h1_uct_vs_heuristic.png")
    return path, HypothesisResult(
        "H1", overall, threshold, passed,
        f"UCT win_rate (mean over wall sets) = {overall:.3f} (target >= {threshold}){draw_info}",
    )


def plot_h2(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    row = _one(agg, pairing_id="rave_vs_uct", sims_a=500, sims_b=500)
    stat = float(row["win_rate_A"])
    threshold = 0.55
    passed = stat >= threshold

    fig, ax = plt.subplots()
    ax.bar(["RAVE vs UCT"], [stat], yerr=[float(row["a_score_std"])], color="seagreen", capsize=6)
    ax.axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} target")
    ax.set_ylim(0, 1)
    ax.set_ylabel("RAVE win rate (500 sims)")
    ax.set_title("H2: RAVE vs UCT @ 500 sims")
    ax.legend()
    path = _save(fig, outdir, "h2_rave_vs_uct.png")
    return path, HypothesisResult(
        "H2", stat, threshold, passed,
        f"RAVE win_rate = {stat:.3f} (target >= {threshold})",
    )


def plot_h3(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    low = _one(agg, pairing_id="uct_budget", sims_a=500)
    high = _one(agg, pairing_id="uct_budget", sims_a=2000)
    win_delta = float(high["win_rate_A"]) - float(low["win_rate_A"])
    time_ratio = (
        float(high["avg_a_move_time_s"]) / float(low["avg_a_move_time_s"])
        if low["avg_a_move_time_s"] > 0
        else float("inf")
    )
    win_thresh, time_thresh = 0.10, 2.0
    passed = win_delta >= win_thresh and time_ratio >= time_thresh

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["500", "2000"], [low["win_rate_A"], high["win_rate_A"]], color="indigo")
    axes[0].set_title(f"win rate (delta {win_delta:+.2f}, need >= {win_thresh})")
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("sims/move")
    axes[1].bar(["500", "2000"], [low["avg_a_move_time_s"], high["avg_a_move_time_s"]],
                color="darkorange")
    axes[1].set_title(f"avg move time (ratio {time_ratio:.1f}x, need >= {time_thresh})")
    axes[1].set_xlabel("sims/move")
    fig.suptitle("H3: budget 500 -> 2000")
    path = _save(fig, outdir, "h3_budget.png")
    return path, HypothesisResult(
        "H3", win_delta, win_thresh, passed,
        f"win-rate delta = {win_delta:+.3f} (>= {win_thresh}); "
        f"time ratio = {time_ratio:.2f}x (>= {time_thresh})",
    )


def plot_h4(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    rows = agg[agg["pairing_id"] == "uct_walls"].sort_values("wall_set")
    b = _one(rows, pairing_id="uct_walls", wall_set="B")
    d = _one(rows, pairing_id="uct_walls", wall_set="D")
    win_delta = abs(float(d["win_rate_A"]) - float(b["win_rate_A"]))
    move_drop = (
        (float(b["mean_move_count"]) - float(d["mean_move_count"])) / float(b["mean_move_count"])
        if b["mean_move_count"] > 0
        else 0.0
    )
    win_thresh, drop_thresh = 0.10, 0.10
    passed = win_delta >= win_thresh and move_drop >= drop_thresh
    # Note: win_rate_A = mean(a_score); draws count 0.5. draw_rate at D is reported in detail
    # because ~15-wall games have the highest draw probability (~12% at full fill).
    draw_rate_d = float(d["draw_rate"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rows["wall_set"], rows["win_rate_A"], marker="o", color="teal")
    axes[0].set_title(
        f"win rate across walls (|B->D delta| {win_delta:.2f}, need >= {win_thresh})\n"
        f"draw_rate at D={draw_rate_d:.2%} (draws count as 0.5)"
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("wall set")
    axes[1].bar(rows["wall_set"], rows["mean_move_count"], color="brown")
    axes[1].set_title(f"mean move count (B->D drop {move_drop:.0%}, need >= {drop_thresh:.0%})")
    axes[1].set_xlabel("wall set")
    fig.suptitle("H4: walls 5 -> 15")
    path = _save(fig, outdir, "h4_walls.png")
    return path, HypothesisResult(
        "H4", win_delta, win_thresh, passed,
        f"|win-rate B->D delta| = {win_delta:.3f} (>= {win_thresh}); "
        f"move-count drop = {move_drop:.1%} (>= {drop_thresh:.0%}); "
        f"draw_rate at D = {draw_rate_d:.2%}",
    )


def write_summary(
    results: list[HypothesisResult], outdir: str | os.PathLike[str]
) -> str:
    """Write results/summary.csv and print one PASS/FAIL line per hypothesis."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {
                "hypothesis": r.hypothesis,
                "statistic": r.statistic,
                "threshold": r.threshold,
                "result": "PASS" if r.passed else "FAIL",
                "detail": r.detail,
            }
            for r in results
        ]
    )
    path = out / "summary.csv"
    frame.to_csv(path, index=False)
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        print(f"[{verdict}] {r.hypothesis}: {r.detail}")
    return str(path)
```

- [ ] **Step 4: Wire plot helpers into the package exports**

```python
# src/hexmcts/analysis/__init__.py
"""Results analysis: load CSV, aggregate swap-cancelled win rates, per-hypothesis plots."""
from .aggregate import aggregate_configs
from .load import load_results
from .plots import (
    HypothesisResult,
    plot_h1,
    plot_h2,
    plot_h3,
    plot_h4,
    write_summary,
)

__all__ = [
    "load_results",
    "aggregate_configs",
    "HypothesisResult",
    "plot_h1",
    "plot_h2",
    "plot_h3",
    "plot_h4",
    "write_summary",
]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/analysis/test_plots.py -v`
Expected: PASS (5 tests)

- [ ] **Step 6: Commit**

```bash
git add src/hexmcts/analysis/plots.py src/hexmcts/analysis/__init__.py tests/analysis/test_plots.py
git commit -m "Add per-hypothesis plots with PASS/FAIL summary"
```

---

## Task 11: cli.py — `python -m hexmcts.experiments run|analyze`

**Files:**
- Create: `src/hexmcts/experiments/cli.py`
- Create: `src/hexmcts/experiments/__main__.py`
- Test: `tests/experiments/test_cli.py`

`run` builds the matrix, derives a `run_id`/`git_sha`, runs the sweep, and prints the summary. `analyze` loads the CSV, aggregates, writes all four plots + the summary CSV. Defaults write under `results/`.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_cli.py
from pathlib import Path

from hexmcts.experiments.cli import main
from hexmcts.experiments.configs import ExperimentConfig

SMOKE = [ExperimentConfig("uct_vs_heuristic", "uct", "heuristic", "A", 0, 10, 0, 2)]


def test_cli_run_then_analyze(tmp_path, monkeypatch):
    csv_path = tmp_path / "results.csv"
    plot_dir = tmp_path / "plots"

    # Patch the matrix builder so the CLI smoke run is tiny and fast.
    import hexmcts.experiments.cli as cli_mod
    monkeypatch.setattr(cli_mod, "build_matrix", lambda *a, **k: SMOKE)

    rc = main(["run", "--out", str(csv_path), "--run-seed", "1", "--run-id", "cli-smoke"])
    assert rc == 0
    assert csv_path.exists()
    rows = csv_path.read_text().strip().splitlines()
    assert len(rows) == 1 + 2  # header + 2 swap rows

    # analyze only needs H1's pairing in the fixture; run on what we produced.
    rc2 = main(["analyze", "--in", str(csv_path), "--plots", str(plot_dir)])
    assert rc2 == 0
    assert (plot_dir / "summary.csv").exists()


def test_cli_unknown_command_returns_nonzero(capsys):
    rc = main(["frobnicate"])
    assert rc != 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments.cli'`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/experiments/cli.py
"""CLI entry point: `python -m hexmcts.experiments run|analyze`."""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import uuid

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results
from hexmcts.analysis.plots import plot_h1, plot_h2, plot_h3, plot_h4, write_summary

from .configs import build_matrix
from .sweep import run_sweep

DEFAULT_CSV = "results/results.csv"
DEFAULT_PLOTS = "results/plots"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _default_run_id() -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _cmd_run(args: argparse.Namespace) -> int:
    matrix = build_matrix(games_per_config=args.games_per_config)
    run_id = args.run_id or _default_run_id()
    summary = run_sweep(
        matrix,
        run_seed=args.run_seed,
        run_id=run_id,
        git_sha=_git_sha(),
        out_path=args.out,
    )
    print(
        f"run_id={run_id} written={summary.games_written} "
        f"skipped(boardgen)={summary.games_skipped} "
        f"already_present={summary.games_already_present} -> {args.out}"
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    df = load_results(args.infile)
    agg = aggregate_configs(df)
    results = []
    for fn in (plot_h1, plot_h2, plot_h3, plot_h4):
        try:
            _, res = fn(agg, args.plots)
            results.append(res)
        except ValueError as exc:
            print(f"[SKIP] {fn.__name__}: {exc}")
    if results:
        write_summary(results, args.plots)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hexmcts.experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the experiment sweep, appending CSV rows")
    p_run.add_argument("--out", default=DEFAULT_CSV)
    p_run.add_argument("--run-seed", type=int, default=0)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--games-per-config", type=int, default=40)
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="aggregate the CSV and write plots + summary")
    p_an.add_argument("--in", dest="infile", default=DEFAULT_CSV)
    p_an.add_argument("--plots", default=DEFAULT_PLOTS)
    p_an.set_defaults(func=_cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse exits non-zero on unknown command/bad args; surface as return code.
        return int(exc.code) if exc.code is not None else 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
```

```python
# src/hexmcts/experiments/__main__.py
"""Enable `python -m hexmcts.experiments`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/experiments/test_cli.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run the full suite + lint**

Run: `python -m pytest tests/experiments tests/analysis -v` then `python -m ruff check src/hexmcts/experiments src/hexmcts/analysis tests/experiments tests/analysis`
Expected: all green; ruff clean.

- [ ] **Step 6: Commit**

```bash
git add src/hexmcts/experiments/cli.py src/hexmcts/experiments/__main__.py tests/experiments/test_cli.py
git commit -m "Add run/analyze CLI entry point"
```

---

## Task 12: Ensure results/ is gitignored

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Confirm `results/` is ignored**

Run: `git check-ignore results/results.csv`
Expected: prints `results/results.csv` (already ignored by the engine plan's `.gitignore`). If it prints nothing, add the entry in Step 2.

- [ ] **Step 2: Add the entry only if missing**

Append to `.gitignore` (skip if already present):

```
results/
```

- [ ] **Step 3: Commit only if changed**

```bash
git add .gitignore
git commit -m "Ignore results output directory"
```

---

## Self-review checklist (done before handoff)

**1. Spec coverage** (design doc + D9):
- `ExperimentConfig` frozen dataclass with all 8 fields + `configs.py` matrix (PAIRINGS, WALL_SETS A/B/C/D=0/5/10/15, per-hypothesis sim budgets) — Task 2 ✓
- Deterministic `game_seed` from run_seed+config+index (NOT swap, per D9 R7 — both swap orientations share a wall layout; stable cross-process hash) + determinism test — Tasks 3 & 4 ✓
- `logging.py` owns exact CSV column list/order (28 cols, schema_version=2) + `schema_version`, asserted in a schema test — Task 3 ✓
- `players_factory` mapping the four keys + budget -> Player — Task 5 ✓
- `sweep.py` loop (configs × game_index × swap), append rows, resumable skip of present rows, catch+record `BoardGenerationError`, even-`games_per_config` requirement (enforced in `ExperimentConfig` + re-asserted in loop) — Tasks 6 & 7 ✓
- `analysis/load.py` load + schema validate — Task 8 ✓
- `analysis/aggregate.py` swap-cancelled `win_rate_A = mean(a_score)` (draws=0.5), `draw_rate = mean(is_draw)`, `a_score_std`, per-swap breakdown, move-count means, timing/sim means — Task 9 ✓
- `analysis/plots.py` one function per hypothesis writing a PNG + PASS/FAIL vs threshold; `write_summary` -> `summary.csv` — Task 10 ✓
- `cli.py` `python -m hexmcts.experiments run|analyze` + `__main__.py` — Task 11 ✓
- Output to gitignored `results/` — Task 12 ✓
- D9 R4 (per-player totals/means derived from MoveRecord list, not struct fields) — `_per_player_stats` in Task 7 ✓
- D9 R5 (BoardGenerationError = rare safety-net skip, recorded, never silently retried) — Task 7 ✓
- D9 R6 defaults (games_per_config=40 even; H3/H4 reference = UCT) — Tasks 2 & 7 ✓
- Tests required by the brief: 2-game smoke sweep producing CSV with exact columns + 2×2 swap rows (Task 7) ✓; CSV schema pinned (Task 3) ✓; seed determinism with winner/move_count stable & timing excluded — note below ✓; color-swap a_score/winner_key units including draw case (Task 6) ✓; aggregate + draw_rate + each hypothesis PASS/FAIL on committed fixture CSV (Tasks 8–10) ✓; plot smoke (Task 10) ✓.

**Note on "seed determinism: winner/move_count stable, timing excluded":** Task 4 pins `derive_game_seed` determinism (the harness's only randomness source). The stronger claim — same seed ⇒ identical `winner`/`move_count` while timing varies — is the sub-project-3 runner's determinism contract (mcts-framework design, "Determinism" edge case), already tested there against the actual players. The smoke sweep (Task 7) exercises the harness end-to-end with real players; re-asserting bit-for-bit game replay here would duplicate sub-project-3's test and require the real player implementations. The harness guarantees identical *inputs* (seed) to that contract.

**2. Placeholder scan:** No "TBD"/"TODO"/"similar to"/"handle edge cases" left. Every code step contains complete code. The one implementer judgement call (exact `hexmcts.players` class names for RAVE/heuristic-sim) is flagged explicitly in Task 5 with concrete fallback names, because those names are owned by sub-projects 3/4 and not re-decidable here.

**3. Type consistency:** `ExperimentConfig` field names identical across configs/sweep/swap-resolution. `derive_game_seed` signature `(run_seed, pairing_id, wall_set, sims_a, sims_b, game_index)` identical in Tasks 3, 4, 7 (no `swap` parameter, per D9 R7). `CSV_COLUMNS` defined once (Task 3, 28 cols, schema_version=2), imported by tests (Tasks 3, 7) and `load.py` (Task 8). `make_player(key, sims)` consistent Tasks 5 & 7. `resolve_swap`/`SwapResolution` (fields: `p1_key`, `winner_key`, `a_score`, `is_draw`) consistent Tasks 6 & 7. `aggregate_configs` output columns (`win_rate_A`, `draw_rate`, `a_score_std`, `win_rate_A_swap0/1`, `mean_move_count`, `move_count_std`, `avg_a_move_time_s`, `sims_a`, etc.) match exactly what `plots.py` (Task 10) and the aggregate tests (Task 9) read. `HypothesisResult` fields consistent Tasks 10. `run_sweep` keyword signature consistent Tasks 7 & 11.
