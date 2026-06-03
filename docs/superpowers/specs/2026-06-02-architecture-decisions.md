# Architecture Decisions — MCTS in Hex (with walls)

Date: 2026-06-02
Owner: Claude (engineering) · Supervisor: PM (Jerzy)
Status: Accepted (PM may veto any item)

This is the cross-cutting design record that binds all sub-projects. Each sub-project
spec references these decisions instead of re-deciding them. Decisions marked
**[PRODUCT]** are ones a supervisor might reasonably want to overrule.

---

## Sub-project map (build order)

| # | Sub-project | Depends on |
|---|-------------|------------|
| 1 | Hex game engine (board, coords, walls, win detection, seeding) | — |
| 2 | Pygame human-vs-computer UI | 1 |
| 3 | MCTS framework + baselines (player interface, UCT, heuristic player, AI-vs-AI runner) | 1 |
| 4 | MCTS enhancements (RAVE, heuristic simulations) | 3 |
| 5 | Experiment harness + analysis (config sweeps, CSV logging, plots) | 3, 4 |

Each sub-project gets its own design doc + implementation plan in this folder.

---

## D1. Language & toolchain

- **Python 3.11+**, single package, `pyproject.toml`.
- **NumPy** for board state and hot-path math (per spec).
- **pytest** for tests, **ruff** for lint+format, **pyright** for type checking
  (the pyright LSP plugin is already enabled in this repo).
- **Performance escape hatch:** keep the engine pure-Python + NumPy first. Only if
  profiling shows MCTS is simulation-bound do we reach for **Numba** on the hot loops
  (playout + win check). PyPy is a fallback runner, not a code dependency. We do
  **not** prematurely optimize.

## D2. Repository layout

```
src/hexmcts/
  engine/        # sub-project 1: board, coords, walls, rules, win detection
  players/       # sub-project 3/4: Player interface, UCT, RAVE, heuristic players
  experiments/   # sub-project 5: runner, configs, CSV logging
  analysis/      # sub-project 5: pandas/matplotlib report generation
  ui/            # sub-project 2: Pygame app
tests/           # mirrors src/ layout
results/         # gitignored CSV/plots output
```

`src/` layout (not flat) so tests run against the installed package and imports are unambiguous.

## D3. Coordinate system **[anchors everything]**

Following the redblobgames hexagons cookbook:

- Board is an **n×n rhombus** (n = 9 fixed by spec), stored as a NumPy array indexed
  `[row, col]`, `row, col ∈ [0, n)`. This is the standard Hex representation and maps
  1:1 to **axial coordinates** (`q = col`, `r = row`).
- **Orientation:** the rhombus is the canonical Hex board where the two players own
  opposite pairs of sides.
- **Six neighbors** of `(r, c)` (the standard Hex adjacency):
  `(r, c-1)`, `(r, c+1)`, `(r-1, c)`, `(r+1, c)`, `(r-1, c+1)`, `(r+1, c-1)`.
  These come in **3 axis pairs**, which is exactly what the wall mechanic needs (D5).
- Neighbor offsets and the 3 axes are defined **once** in `engine` and reused everywhere
  (UI rendering, heuristics, win detection). No other module hard-codes hex geometry.

## D4. Players & win condition **[PRODUCT]**

- Two players. **Player 1 (VERTICAL)** connects **top edge ↔ bottom edge** (rows 0 and n-1).
  **Player 2 (HORIZONTAL)** connects **left edge ↔ right edge** (cols 0 and n-1).
- Win = an unbroken chain of one's own stones linking one's two edges, where "linked"
  means adjacency through the 6-neighbor graph **with wall-blocked edges removed** (D5).
- Hex cannot draw; the engine asserts this invariant in tests.

## D5. Wall mechanic **[PRODUCT — key interpretation of the spec]**

The spec says walls are edges that "block a path" in one of three directions
(horizontal, diagonal-up, diagonal-down), belong to no player, and are fixed for the game.

**Chosen model:** a wall is a **blocked edge between two adjacent cells**. It removes that
edge from the adjacency graph, for **both** players, for the whole game.

- The three "directions" map to the **3 hex axes** (each cell has 6 edges = 3 axis pairs).
- Placement legality is unaffected — a player may still place a stone on either cell
  touching a wall; the stones simply are **not considered connected across the wall**.
- Win-connectivity (D4) and all pathfinding use the **same** wall-aware adjacency graph.

**Generation (per spec):**
- Wall count is a config parameter (experiment configs A/B/C/D = 0/5/10/15 walls).
- Walls are placed at random from a seeded RNG, then a **BFS/DFS solvability check**
  confirms that *both* players still have at least one possible edge-to-edge path in the
  empty board's wall-aware graph. If either player is cut off, regenerate (bounded retries,
  then raise).

> If the PM intends a different reading (e.g. walls occupy whole cells, or block a player
> from entering a cell rather than severing an edge), this is the one decision to correct
> early — it ripples into the UI and heuristics.

## D6. Reproducibility **[hard requirement from spec]**

- All randomness flows through an explicit **seed**: wall generation and every simulation
  playout. No bare `random()` / `np.random` global calls in library code.
- Each game/experiment records its seed so any run replays bit-for-bit.
- A single seed fully determines: wall layout + all playout randomness for a game.

## D7. Engine ↔ players contract (preview; finalized in sub-project 1 spec)

The engine exposes an immutable-ish `GameState` with the minimal surface MCTS needs:
`legal_moves()`, `apply(move) -> GameState` (or `make/undo` for speed), `current_player`,
`is_terminal()`, `winner()`, plus a fast `clone()`. Players depend only on this interface,
never on board internals. This is what lets sub-projects 3–5 be designed against a stable API.

## D8. Testing & verification strategy

- **Engine:** property/unit tests — adjacency symmetry, no-draw invariant, walls actually
  sever connectivity, solvability check never yields an unwinnable board, seed determinism.
- **Players:** UCT must beat a random player decisively; sanity games finish; determinism
  under fixed seed.
- **Harness:** small smoke run (e.g. 2 games) wired into tests; full sweeps run offline.
- TDD where the contract is crisp (engine rules, win detection). Exploratory spikes allowed
  for MCTS tuning, but landed behind tests.

---

## D9. Cross-cutting resolutions (post-design review, 2026-06-02)

Resolved after reviewing all five sub-project designs together. These bind every sub-project
and override any looser wording in the individual docs.

- **R1 — Naming.** `PlayerId` (alias for `int`, values `1`/`2`) is the *side* a stone belongs
  to. `Player` is the **strategy Protocol** (`choose_move`/`reset`). The engine exports
  `PlayerId`; the players package owns `Player`. (Resolves the engine's `Player = int` vs.
  sub-project #3's `Player` protocol collision. The earlier `Player = int` in D7/engine doc is
  renamed `PlayerId`.)
- **R2 — Reward convention.** Backprop uses **`+1` for a win / `0` for a loss**, scored from
  the perspective of the player who moved into the node (mover-perspective `Q`). RAVE's AMAF
  update reuses the **same** outcome `z`. No `+1/-1` variant.
- **R3 — RNG substreams.** A game's randomness derives from `game_seed` via
  `np.random.SeedSequence(game_seed)`, whose `.spawn(2)` yields one `Generator` per player so
  the two players' draws are independent and the game replays bit-for-bit across NumPy versions.
  The match runner owns this; players receive the `Generator`, never create one.
- **R4 — Result struct ownership.** `GameResult` carries the `MoveRecord` list (per-move player,
  move, seconds, simulations) + `total_seconds`. Per-player totals/means (e.g. `a_total_sims`,
  `a_avg_move_time_s`) are **derived by the experiment harness** from that list — they are
  CSV-derived columns, not duplicated fields on the struct.
- **R5 — Board generation at high wall counts.** `GameState.new_game` guarantees a solvable
  board by **deterministically re-rolling wall layouts from the seed's RNG** up to
  `MAX_RETRIES`, raising `BoardGenerationError` only if no solvable layout is found. At 9×9 with
  ≤15 walls this is effectively never. The harness's "skip-and-record" path for
  `BoardGenerationError` is a rare safety net that preserves replay, **not** the normal route.
- **R6 — Experiment defaults.** `games_per_config = 40` (≥ spec's 20 min, even for swap
  balance); H3/H4 use plain **UCT** as the reference MCTS family; final MCTS move = **robust
  child** (most-visited). All three are [PRODUCT] tunables the PM may change without redesign.
- **R8 — Draws are possible with walls. [PRODUCT — affects MCTS reward + all hypotheses]**
  Walls remove edges, so the classic Hex no-draw theorem does NOT hold: a full board can end
  with neither player connected (empirically ~12% of full random fills at 10 walls). The
  engine models this — a full board is terminal, `winner()` is None, `is_draw()` is true.
  **PM decision (confirmed 2026-06-03): a draw scores as HALF A WIN (0.5) for each side.**
  This was not anticipated in the spec (which only stated "no draws" for *classic* Hex):
  (a) MCTS backprop reward — win=+1, loss=0, **draw=0.5** (extends R2);
  (b) win-% hypotheses H1–H4 — a draw counts as **0.5 win** for each player, and a separate
  **draw-rate** column is reported alongside. Draws are rare at low wall counts and most
  common at config D (15 walls). The engine stays scoring-agnostic (it only reports
  `is_draw()`); the 0.5 convention lives in the MCTS reward and the harness aggregation.
- **R7 — Color-swap shares one seed.** `game_seed` is derived from `run_seed` + config +
  `game_index` **only** — **not** `swap`. The two color-swapped games of a logical
  `(config, game_index)` therefore face the **identical wall layout**, which is what isolates
  first-move advantage (the spec's "play twice with order swapped, average to cancel first-move
  advantage"). Seating (who is color 1) is the sweep's choice; the per-player RNG streams still
  differ by seat via `SeedSequence(game_seed).spawn(2)`. (Fixes a self-contradiction in the
  original harness design, which both required identical layouts and fed `swap` into the seed.)
- **R9 — H4 measures wall effect via game length + draws, not a mirror-match win-rate (PM, 2026-06-03).**
  The spec's H4 ("walls 5→15 change *skuteczność* by ≥10% AND shorten games by ≥10%") was
  operationalized as a UCT-vs-UCT mirror match, whose win-rate is ~0.5 at every wall count by
  construction and so can never show a wall effect. "Skuteczność" in the spec (§4.4) is broader
  than win-% (it also lists move time, #sims, game length, result stability). Resolution: H4's
  PASS/FAIL verdict is the spec's concrete, measurable clause — **average game length shortens
  by ≥10% from wall set B(5) to D(15)** — and the algorithms' *effectiveness* change is reported
  descriptively via **draw-rate** (a real behavioural effect of walls). The "who wins as walls
  change" question is covered by H1, which varies walls against a *different* opponent. See
  `analysis/plots.py::plot_h4`.
