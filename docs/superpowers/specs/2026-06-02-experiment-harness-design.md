# Sub-project 5 — Experiment Harness + Results Analysis Design

Date: 2026-06-02
Status: Accepted (PM may veto)
Depends on: [architecture decisions](2026-06-02-architecture-decisions.md), [hex game engine](2026-06-02-hex-game-engine-design.md), sub-project 3 (player interface + AI-vs-AI runner), sub-project 4 (RAVE + heuristic simulations)

## Purpose

Turn the four research hypotheses into reproducible, automated experiments. The harness
enumerates configurations (player pairing × wall count × sim budget), runs the
sub-project-3 match runner over many seeds with player-order swap, and appends one row per
game to a CSV in gitignored `results/`. The analysis layer reads that CSV with pandas and
emits per-hypothesis tables and plots. The harness **orchestrates and logs**; it never
implements game play or move selection.

## Components (`src/hexmcts/experiments/`, `src/hexmcts/analysis/`)

- `configs.py` — declares the experiment matrix and budgets; builds `ExperimentConfig` rows.
- `sweep.py` — the sweep loop: iterates configs × seeds, calls the sub-project-3 runner
  once per (config, seed) with color-swap, writes CSV rows. Resumable (skips rows already
  present for a given run id).
- `players_factory.py` — maps a player key (`"uct"`, `"rave"`, `"uct_heur"`, `"heuristic"`)
  + a sim budget to a constructed `Player`. Centralizes how the four players are built so
  config rows stay declarative.
- `logging.py` — owns the CSV schema (column order + dtypes) and append/read helpers.
- `analysis/load.py` — load CSV, validate schema, derive helper columns.
- `analysis/aggregate.py` — color-swap averaging + per-config aggregates (win %, std dev).
- `analysis/plots.py` — one function per hypothesis, saves PNGs to `results/plots/`.
- `cli.py` — `python -m hexmcts.experiments run|analyze` entry point.

## Experiment-config representation

A run is described by an `ExperimentConfig` (a frozen dataclass; serialized into every CSV
row so the CSV is self-describing):

```python
@dataclass(frozen=True)
class ExperimentConfig:
    pairing_id: str        # e.g. "uct_vs_heuristic"
    player_a_key: str      # "uct" | "rave" | "uct_heur" | "heuristic"
    player_b_key: str
    wall_set: str          # "A" | "B" | "C" | "D"
    n_walls: int           # 0 | 5 | 10 | 15  (board size fixed 9)
    sims_a: int            # sim budget per move for player A (0 for rule-based)
    sims_b: int
    games_per_config: int  # >= 20 (see assumptions)
```

`HexConfig(size=9, n_walls=n_walls)` is built from the row. The matrix is generated in
`configs.py` from explicit lists: `PAIRINGS`, `WALL_SETS = {"A":0,"B":5,"C":10,"D":15}`,
and the sim budgets each hypothesis needs (below). The matrix is enumerated, not implicit,
so the exact set of configs is reviewable in code and reproduced verbatim from the CSV.

The pairings that must exist (others optional):
- H1: `uct` vs `heuristic`.
- H2: `rave` vs `uct`, both at `sims=500`.
- H3: `uct` (or `rave`) self-pairing at `sims=500` **and** `sims=2000` — same opponent
  family, only the budget differs, so the budget delta is the only variable.
- H4: any fixed MCTS pairing run across wall sets B and D (5 vs 15).

## Seed assignment & recording (reproducibility, D6)

- A run has one **base seed** (`run_seed`, recorded). Every game's seed is derived
  deterministically: `game_seed = stable_hash(run_seed, pairing_id, wall_set, sims_a, sims_b, game_index)`,
  reduced to a 64-bit int. **`swap` is deliberately NOT a seed input (D9 R7)** — see below.
  Same inputs ⇒ same game seed ⇒ bit-for-bit replay (walls + all playout RNG, per D6). The
  match runner receives that seed and builds the per-player `np.random.Generator` from it
  via `SeedSequence(game_seed).spawn(2)`; the harness adds no other randomness.
- For each config we play `games_per_config` games. Each logical game (`game_index`) is
  played **twice**: once with (A as P1, B as P2) and once swapped (B as P1, A as P2),
  sharing the **same `game_seed`** so the two orderings face the **identical wall layout** —
  this is precisely what isolates first-move advantage. Because `swap` is excluded from the
  seed, both orientations get the same walls; only the per-player RNG streams differ by seat
  (A draws P1's stream when `swap=0`, P2's stream when `swap=1`). `swap` ∈ {0,1} is decided by
  the sweep's seating and recorded as a CSV column (and is part of the resumable row-key), but
  it does **not** feed `game_seed`.
- The seed, run id, code git SHA, and full config are all columns, so any single row
  re-runs in isolation.

## CSV row schema (one row per game; explicit, stable columns)

| Column | Type | Meaning |
|--------|------|---------|
| `run_id` | str | UUID/timestamp tag for the sweep run |
| `git_sha` | str | code revision the run was produced with |
| `schema_version` | int | bumped only on incompatible CSV changes |
| `pairing_id` | str | e.g. `uct_vs_heuristic` |
| `wall_set` | str | `A`/`B`/`C`/`D` |
| `n_walls` | int | 0/5/10/15 |
| `board_size` | int | 9 (recorded for completeness) |
| `game_index` | int | 0..games_per_config-1 |
| `swap` | int | 0 = A is P1; 1 = A is P2 (order swapped) |
| `game_seed` | int | seed that fully determines this game |
| `player_a_key` | str | `uct`/`rave`/`uct_heur`/`heuristic` |
| `player_b_key` | str | same domain |
| `sims_a` | int | sim budget/move for A (0 if rule-based) |
| `sims_b` | int | sim budget/move for B |
| `p1_key` | str | who actually moved first this game (resolves swap) |
| `winner_player` | int | 1 or 2 (engine winner; Hex never draws) |
| `winner_key` | str | player key that won (derived: maps winner_player via swap) |
| `a_won` | int | 1 if player A won, else 0 (swap-resolved) |
| `move_count` | int | total moves played (game length) |
| `a_total_move_time_s` | float | summed A move-selection time |
| `b_total_move_time_s` | float | summed B move-selection time |
| `a_avg_move_time_s` | float | A mean per-move selection time |
| `b_avg_move_time_s` | float | B mean per-move selection time |
| `a_total_sims` | int | total simulations A ran this game |
| `b_total_sims` | int | total simulations B ran this game |
| `duration_s` | float | wall-clock for the whole game |

`winner_player`, `move_count`, per-move times, and sims come straight from the
sub-project-3 result struct; `winner_key`/`a_won` are the harness's swap-resolution. The
column set + order is asserted by a schema test (below).

## Color-swap averaging (how it's computed)

Because each (config, game_index) is played at `swap=0` and `swap=1` over the identical
wall layout, the **first-move-advantage-cancelled win rate** for player A in a config is:

```
win_rate_A = mean(a_won)           # over all rows of the config (both swap values)
```

Averaging `a_won` across the two swap orientations is exactly the spec's "play twice with
order swapped, average to cancel first-move advantage": half the rows have A moving first,
half second. We additionally report the per-swap breakdown (`a_won` grouped by `swap`) so a
large gap between them flags a first-move-advantage artifact rather than algorithm strength.
**Result stability** = `std` (and 95% CI via normal approx) of `a_won` and of `move_count`
across the config's rows. Timing/sim aggregates use the mean of `a_avg_move_time_s` etc.

## Analysis & plots — which output answers which hypothesis

Each `analysis/plots.py` function consumes the aggregated frame and writes a PNG + prints a
pass/fail line against the hypothesis threshold.

- **H1 — UCT ≥60% vs heuristic.** Bar chart of `win_rate_A` (UCT) per wall set, with the
  60% line. Pass if win_rate_A ≥ 0.60 (overall and ideally per wall set).
- **H2 — RAVE ≥55% vs UCT at ~500 sims.** Bar of RAVE win_rate vs UCT (sims_a=sims_b=500),
  error bars = std dev, with the 55% line. Pass if ≥ 0.55.
- **H3 — sims 500→2000 raises win-rate ≥10% and ≥2× move time.** Two paired plots: (a)
  grouped bars of MCTS win-rate at 500 vs 2000 (Δ ≥ 0.10); (b) bars of `a_avg_move_time_s`
  at 500 vs 2000 (ratio ≥ 2.0). Both panels must pass.
- **H4 — walls 5→15 shift win-rate ≥10% and shorten game ≥10%.** (a) line/bar of win_rate
  across wall sets A→D for a fixed pairing (|Δ(B→D)| ≥ 0.10); (b) bar of mean `move_count`
  per wall set (B→D drop ≥ 10%). Both panels must pass.

A summary table (`results/summary.csv` / printed) lists each hypothesis, the measured
statistic, the threshold, and PASS/FAIL — the single artifact that verifies the project.

## Edge cases & invariants

- Rule-based heuristic player has `sims = 0`; timing still recorded, sim columns are 0.
- `BoardGenerationError` from the engine at high wall counts (D15) is caught per game,
  logged, and that seed is **skipped and recorded as skipped** (never silently retried with
  a different seed, which would break replay). Aggregates report the realized game count.
- A config with an odd `games_per_config` cannot be perfectly swap-balanced; the harness
  requires it to be **even** (asserted) so swap=0/1 counts match.
- CSV append is resumable: re-running a partially-complete sweep skips (run_id, config,
  game_index, swap) rows already present, so a crash mid-sweep loses no work.
- Floating-point move times are not part of replay determinism (only winners/moves are);
  timing is wall-clock and may vary, which is why win-rate/length use deterministic columns.

## Testing strategy

- **Smoke sweep in CI:** a tiny matrix (1 pairing, 2 wall sets, `games_per_config=2`,
  sims≈10) runs end-to-end in `tests/experiments/`, asserting a CSV is produced with the
  exact column set and 2×2 swap rows. Fast enough for CI; full sweeps run offline.
- **CSV schema stability:** a test pins the column list + order + `schema_version`; any
  change must bump the version and update the test (prevents silent schema drift).
- **Seed determinism:** same `run_seed` + config ⇒ identical `game_seed` and identical
  `winner_player`/`move_count` across two runs (timing columns excluded).
- **Color-swap resolution:** unit tests on `a_won`/`winner_key` derivation for both swap
  values given a synthetic runner result.
- **Analysis on a fixture CSV:** a committed small fixture CSV (hand-built, known answers)
  drives tests of `aggregate` (win_rate, std dev, swap balance) and each hypothesis
  pass/fail decision; plot functions are smoke-tested (file written, no exception).

## Out of scope

Move-selection logic, the match runner itself, the engine, and the UI (all earlier
sub-projects). No live dashboards, no distributed/cluster execution, no statistical
significance testing beyond mean ± std/CI, no hyperparameter auto-tuning. The harness reads
the players and runner as given and only orchestrates, logs, aggregates, and plots.

## Assumptions (PRODUCT / tunable — PM may overrule)

- **[PRODUCT] `games_per_config` = 40** (≥ the spec's 20 minimum; even for swap balance).
  Trades runtime for tighter CIs; lower it to 20 for quick passes.
- **[PRODUCT] Sim budgets:** H1/H2 at 500 sims/move; H3 compares 500 vs 2000. These are the
  "limited sims" figures from the hypotheses and are config constants, easy to retune.
- **[PRODUCT] Plot styling:** seaborn default theme, one PNG per hypothesis at 150 dpi,
  consistent color per player key; purely presentational.
- **[PRODUCT]** H3/H4 use UCT as the reference MCTS family; could instead use UCT+RAVE.
- **[ASSUMPTION]** The sub-project-3 result struct exposes per-player total sims and
  per-move times; if it only reports per-move time lists, the harness derives totals/means.
