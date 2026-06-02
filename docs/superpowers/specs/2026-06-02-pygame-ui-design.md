# Sub-project 2 — Pygame Human-vs-Computer UI Design

Date: 2026-06-02
Status: Accepted (PM may veto)
Depends on: [architecture decisions](2026-06-02-architecture-decisions.md), [engine design](2026-06-02-hex-game-engine-design.md)

## Purpose

A small Pygame app to run **human-vs-computer** play sessions and collect the user-test data
the project spec requires (≥5 testers): game result, number of moves, total game time, and a
subjective difficulty rating. It must render the 9×9 rhombus board, the stones, and — the
unusual part — the **walls that sit on edges between cells** clearly. The UI is a *consumer* of
the engine (`GameState`) and of the `Player` protocol (sub-project #3); it owns no game logic and
re-derives no hex geometry.

Lives in `src/hexmcts/ui/`. Run via `python -m hexmcts.ui`.

## Hex-to-pixel rendering

- Follows the **redblobgames hexagons** axial→pixel formulas. We render **pointy-top** hexagons.
  *Justification:* with pointy-top, the n×n rhombus tilts so VERTICAL (P1, top↔bottom) and
  HORIZONTAL (P2, left↔right) read as genuinely top/bottom and left/right edges of a diamond,
  matching the engine's player semantics; each row is offset by half a hex, which is the natural
  Hex board picture.
- Pixel center for axial `(q=col, r=row)` with size `s`:
  `x = s * √3 * (q + r/2)`, `y = s * 3/2 * r`, then a constant board origin offset.
- Geometry inputs (n, the 6 neighbor offsets, the 3 axes) are **imported from `engine`**, never
  re-listed here. The UI adds only *pixel* constants (hex size, margins, line widths).
- A single `layout` helper exposes `cell_to_pixel(move) -> (x,y)` and `pixel_to_cell((x,y)) ->
  Move | None` (nearest-center hit test, rejecting clicks outside the board). These two pure
  functions are the unit-test surface (see Testing).

## Board layout & visuals  **[PRODUCT — palette is a placeholder the PM may veto]**

- Window: fixed size (assume **900×800**) with the board centered and a side/footer status strip
  (current player, move count, elapsed time, "AI thinking…" spinner).
- Empty cell fill: light neutral; thin border per hex.
- **Player colors:** P1 (VERTICAL) = blue, P2 (HORIZONTAL) = red (**assumption**). The four board
  borders are tinted with the owning player's color (top+bottom blue, left+right red) so testers
  see the win goals without instruction.
- **Wall rendering (the key visual):** a wall is a *blocked edge between two adjacent cells*
  (engine D5), so it is drawn as a **thick dark segment along the shared hex edge** between those
  two cells — i.e. on the perpendicular bisector of the line joining the two cell centers, clipped
  to the shared edge length. Because each cell has 3 axis-pairs of edges, the three wall
  "orientations" (horizontal, diagonal-up, diagonal-down) fall out naturally from *which* shared
  edge it is — no special-casing per orientation. Walls are drawn on top of cell fills and have a
  distinct color/thickness so they never look like a stone or a cell border.
- **Stones:** filled circle in the owning player's color, inset within the hex.
- **Legal-move highlighting:** on the human's turn, hovering a legal (empty) cell highlights it;
  optionally all legal cells get a faint tint. Source of truth is `state.legal_moves()`.
- **Winner highlight:** on terminal state, dim the board and overlay the winning chain by
  re-coloring/outlining the connected stones; show the winner banner.

## Screen / state flow

A tiny state machine with three screens:

1. **Menu** — tester selects:
   - **Opponent AI variant** (the `Player` implementations exposed by sub-project #3/#4, listed by
     `player.name`; e.g. Random, Heuristic, UCT, RAVE).
   - **Wall config A/B/C/D** = 0/5/10/15 walls (per architecture D5).
   - **Seed** (integer; blank → random seed, which is then recorded).
   - Optional: which side the human plays (P1/P2). **Assumption:** default human = P1.
   "Start" builds `GameState.new_game(HexConfig(size=9, n_walls=cfg), seed)` and resets the chosen
   `Player`.
2. **Play** — renders the board and runs the turn loop below.
3. **Result** — shows outcome and **captures the human-test fields**: result (win/loss + which
   player won), move count, total game time (auto-filled), and a **subjective difficulty rating**
   the tester enters (**assumption: 1–5 Likert, 1=easy … 5=hard — PM may veto scale/range**).
   "Save & next" writes one CSV row (below) and returns to Menu.

## Input handling & turn loop

- The loop alternates **human** and the selected **Player**, driven by `state.current_player` and
  the human-side choice.
- **Human turn:** `MOUSEBUTTONDOWN` → `pixel_to_cell` → if the move is in `legal_moves()`,
  `state = state.apply(move)` (functional API; UI never mutates engine internals). Illegal/out-of-
  board clicks are ignored. Move count increments; a wall-clock timer accumulates only across the
  whole game (start at first move, stop at terminal).
- **AI turn:** call `player.choose_move(state, rng)` with the game's seeded
  `np.random.Generator`, then `state.apply(move)`.
- **UI-freeze concern:** a strong UCT/RAVE search can take seconds; calling `choose_move` on the
  main thread would freeze the event loop (no redraw, OS "not responding"). **Mitigation:** run
  `choose_move` on a **worker thread** (one move at a time), while the main thread keeps pumping
  events and animating an "AI thinking…" spinner; when the worker posts its result (via a queue /
  custom pygame event), the main thread applies the move. The engine state handed to the worker is
  a `clone()` so there's no shared-mutable-state race; only the returned `Move` crosses back. This
  keeps the determinism guarantee (single seeded RNG) intact since exactly one search runs at a
  time. *Fallback if threading proves flaky:* run AI in-thread but draw the spinner one frame
  before blocking — acceptable for weak/fast players, flagged as a known limitation.
- After every applied move: check `is_terminal()`; if true → Result screen.

## Human-test session logging  **[reuses the `results/` convention]**

- Append-only CSV at `results/ui_sessions.csv` (the gitignored `results/` dir from architecture
  D2), one row per completed game. Header written if the file is new.
- Schema (chosen to be a clean superset-compatible sibling of the future experiment-harness CSV,
  so sub-project #5 can union them):

  | column | meaning |
  |--------|---------|
  | `timestamp` | ISO-8601 local time the game ended |
  | `tester_id` | free-text/initials entered on Menu (anonymizable) |
  | `seed` | the integer seed actually used (recorded even if random) |
  | `wall_config` | `A`/`B`/`C`/`D` |
  | `n_walls` | 0/5/10/15 (redundant-but-explicit) |
  | `ai_variant` | the opponent `Player.name` |
  | `human_player` | 1 or 2 |
  | `winner` | 1 or 2 |
  | `human_won` | bool |
  | `n_moves` | total moves played |
  | `game_time_s` | total wall-clock game time, seconds |
  | `difficulty_rating` | tester's subjective score (scale per assumption above) |

- A move log (per-move JSON/CSV keyed by seed) is **out of scope** but the seed makes any game
  fully replayable later if needed (architecture D6).

## Testing strategy

- **Pure rendering math (unit tests, no display):** round-trip `cell_to_pixel`/`pixel_to_cell`
  for every cell; centers strictly increase along each axis; the wall-segment endpoints for a
  given edge lie on the bisector between the two cell centers and match for the edge `(a,b)` and
  `(b,a)`; click hit-testing maps near-center pixels to the right cell and rejects off-board
  pixels. CSV-row builder produces the exact schema above from a finished `GameState` + form data.
- **Turn-loop logic (headless):** drive the state machine with a scripted fake `Player` and
  synthetic input events (no real window via `SDL_VIDEODRIVER=dummy`); assert that legal moves
  apply, illegal clicks are ignored, the worker-thread result is applied exactly once, and a
  terminal state transitions to Result with correct move count / winner.
- **Smoke test:** `python -m hexmcts.ui` boots, renders one frame headless, and exits cleanly.
- **Manual checklist** (the irreducibly visual parts): walls render on the correct edges in all 3
  orientations and look distinct from borders/stones; player colors and tinted goal-borders are
  legible; spinner shows during AI thinking and the window stays responsive; winner highlight
  traces the actual winning chain.

## Out of scope

All game rules, win detection, wall generation, and adjacency (engine, sub-project #1); any MCTS /
heuristic logic and the `Player` implementations (sub-projects #3/#4); experiment orchestration,
config sweeps, aggregate analysis, and plots (sub-project #5). The UI imports the engine and the
`Player` protocol and nothing else for logic.

## Open assumptions for PM (vetoable)

- Color scheme (P1 blue / P2 red, neutral cells, dark walls) and window size.
- Difficulty rating scale (1–5 Likert).
- Default human side = P1; option to switch is a nice-to-have.
- Logging only aggregate per-game rows (no per-move trace) for the user study.
