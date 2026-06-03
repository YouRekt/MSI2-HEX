# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Academic project (MSI2, Warsaw University of Technology): apply **Monte Carlo Tree Search** to a modified game of **Hex** (fixed 9×9 board with randomly-placed immutable **edge-walls**) and empirically compare algorithm variants. Spec: `docs/MSI___Project_2.pdf` (Polish; `docs/` is gitignored except `docs/superpowers/`).

Design specs and implementation plans live in `docs/superpowers/specs/` and `docs/superpowers/plans/`. **`docs/superpowers/specs/2026-06-02-architecture-decisions.md` (sections D1–D9 / R1–R8) is the binding design record — read it first.**

## Setup & commands

```bash
python -m pip install -e ".[dev]"                  # core + pytest/ruff
python -m pip install -e ".[dev,analysis,ui]"      # + pandas/matplotlib/seaborn + pygame-ce

python -m pytest -q                                # whole suite (~190 tests, ~100s)
python -m pytest tests/engine -q                   # one package
python -m pytest tests/players/test_uct.py -v      # one file
python -m pytest path::test_name -v                # one test
python -m ruff check src tests                     # lint (ruff is the formatter+linter)

python -m hexmcts.experiments run    --out results/run.csv   # run the experiment sweep
python -m hexmcts.experiments analyze --csv results/run.csv  # aggregate + per-hypothesis plots
python -m hexmcts.ui                                          # launch the human-vs-AI UI
python -m hexmcts.ui --smoke                                  # one-frame headless boot
```

Notes: **Python 3.14** here — use **`pygame-ce`** (the `ui` extra), not `pygame` (no 3.14 wheel). UI tests run headless via `SDL_VIDEODRIVER=dummy` (set in `tests/ui/conftest.py`). `results/` and `*.csv` are gitignored (except the committed analysis fixture).

## Architecture (5 layers, each `src/hexmcts/<pkg>/`)

- **`engine/`** — `GameState` over a NumPy `int8` board. Hex geometry (6 neighbours = 3 axis-pairs) lives **only** in `geometry.py`; everything imports it. Walls are blocked **edges** (`walls.py`), generated from a seed with a BFS solvability guarantee. Win detection is an **incremental union-find** (`dsu.py`) with 4 virtual edge-nodes and O(1) rollback; the search hot path uses `make`/`undo`, the functional path uses `apply`/`clone`.
- **`players/`** — `Player` Protocol (`choose_move(state, rng)->Move`, `reset`). `UCTPlayer` (4-phase UCT + MCTS-Solver for proven terminals, robust-child final move, pluggable `PlayoutPolicy`), `HeuristicPlayer` (wall-aware `conn_dist` 0-1 BFS), `RandomPlayer`; enhancements `UCTRavePlayer` (AMAF + Silver β) and `UCTHeuristicSimPlayer` (`HeuristicPlayout`).
- **`experiments/`** — `runner.py` (`play_game`/`play_match`, `GameResult`/`MoveRecord`, per-player `SeedSequence(seed).spawn(2)`), plus the harness: `configs.py` (H1–H4 matrix), `logging.py` (27-col CSV, `schema_version=2`), `players_factory.py`, `sweep.py` (resumable), `cli.py`.
- **`analysis/`** — `load`/`aggregate` (swap-cancelled win-rate, draw-rate) / `plots` (one PASS/FAIL plot per hypothesis).
- **`ui/`** — pure `layout` (pointy-top axial→pixel), headless `GameController` (Menu→Play→Result), `AIWorker` (AI on a thread vs a `clone()`), `render`, `session` CSV, `__main__`.

## Critical invariants (easy to get wrong)

- **Reproducibility (R3/R6/R7):** all randomness flows through a passed `np.random.Generator`; no global RNG in library code. A game's seed determines walls + playouts. The experiment harness derives `game_seed` **excluding `swap`** so both color-swapped games share one wall layout.
- **Reward / draws (R2/R8):** win=+1, loss=0, **draw=0.5** (mover-perspective). Walls remove edges, so the Hex no-draw theorem does **not** hold: a full board can have **no winner**. `GameState.winner()` returns `PlayerId | None` (None = draw); `is_terminal()` is true on a win **or** a full board; `is_draw()` distinguishes. Never assume `winner in (1, 2)`. The experiment `a_score` is decided by **color**, not player key (self-pairings would otherwise always score player A a win).
- **Player orientation:** P1 (VERTICAL) connects top↔bottom rows; P2 (HORIZONTAL) connects left↔right cols.

## Conventions

- TDD: failing test → minimal impl → pass → commit. Frequent small commits.
- **Commit messages: short and imperative. NEVER add a `Co-Authored-By` / co-author trailer.**
- Don't re-derive hex geometry outside `engine/geometry.py`.

## UI (dark-neon, full human-study tool)

The UI is a full human-vs-AI study tool (overhaul plan: `docs/superpowers/plans/2026-06-03-ui-overhaul.md`). Dark-neon theme, glow stones, HUD bar. Three screens via the headless `GameController` (MENU → PLAY → RESULT): the **Menu** picks opponent (UCT/RAVE/UCT+heuristic-sim/Heuristic) + difficulty (Easy/Medium/Hard → 100/500/2000 sims via `build_ui_player`) + colour + wall set + seed; **real opponents** run on the `AIWorker` thread; **Result** shows the winning-chain highlight, a 1–5 difficulty rating, and Play Again / New Game / Quit, appending one `results/ui_sessions.csv` row per game. Headless `widgets.py` (no pygame) keeps menu/result logic unit-testable; `chain.py` extracts the winning path. Remaining: the human study itself (spec §4.5, ≥5 testers).
