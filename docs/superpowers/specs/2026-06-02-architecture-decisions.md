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
