# UI Overhaul Design — dark-neon theme, opponent selection, replay flow

**Date:** 2026-06-03
**Status:** Approved direction (PM answered the three design questions on 2026-06-03)
**Supersedes the placeholder parts of:** `2026-06-02-pygame-ui-design.md` (the headless core, Layout, AIWorker, session CSV all stay; only the *visuals*, the *menu/result screens*, and the *opponent wiring* change).

## Problem

The shipped UI is a tested headless core plus a deliberately minimal renderer. As a play/study tool it has three gaps the PM called out:

1. **It looks "drawn in Paint."** Flat single-colour fills, 1px aliased hex borders, plain `SysFont` text lines, no depth, no antialiasing.
2. **No opponent selection.** The interactive loop hardcodes a built-in `RandomFallbackPlayer`; the real UCT/RAVE/Heuristic/UCT+HeuristicSim players are never reachable.
3. **No new game after one ends.** The loop starts one fixed game (seed 1, 5 walls) and the only exit is closing the window.

## Decisions (from PM, 2026-06-03)

- **Visual direction:** **Dark mode / neon.** Dark slate background, glowing player colours (cyan P1 vs magenta P2), neon-tinted goal edges, high contrast.
- **AI selection:** **All four players selectable** (UCT, RAVE, UCT+HeuristicSim, Heuristic) **plus an Easy/Medium/Hard difficulty** that sets the MCTS simulation budget (100 / 500 / 2000). Difficulty is ignored for the rule-based Heuristic.
- **Flow:** **Full menu + replay options.** A Menu screen configures everything; the Result screen offers **Play Again** (same settings), **New Game** (back to menu), **Quit**, and a 1–5 **difficulty rating** that is written to the session CSV.

## Scope

In scope: a new dark-neon `theme`, a polished `render` (antialiased board, glossy/glowing stones, depth, a real HUD bar, winning-chain highlight), interactive **Menu** and **Result** screens with clickable widgets, wiring the **real opponents** through the existing `make_player` factory, a difficulty→sims mapping, and calling `append_session_row` from the live loop.

Out of scope: changing the engine, the experiment harness, the headless controller state machine *contract* (we extend it, not rewrite it), or the `Layout` geometry. No new dependencies beyond `pygame-ce` (already present).

## Architecture

The clean split stays: **`controller.py` remains pure/headless** (no pygame), **`__main__.py` owns all pygame I/O.** We add a small, also-headless **widgets** model so menu/result interactions stay unit-testable, and a pygame-side **widget renderer**.

### 1. Theme (`ui/theme.py`) — rewrite the palette, keep the constant *names*

Dark-neon palette so `render`/tests keep importing the same symbols:

| Constant | Old | New (dark-neon) |
|---|---|---|
| `BG` | `(245,245,242)` | `(18,20,28)` deep slate |
| `PANEL` | – (new) | `(28,32,44)` raised panels/HUD bar |
| `CELL_FILL` | `(224,224,220)` | `(40,46,60)` |
| `CELL_FILL_ALT` | – (new) | `(46,52,68)` subtle 2-tone for depth |
| `HEX_BORDER` | `(120,120,120)` | `(70,78,98)` |
| `WALL` | `(30,30,30)` | `(240,180,40)` amber, reads on dark |
| `P1_COLOR` | blue | `(40,220,235)` neon cyan |
| `P2_COLOR` | red | `(235,55,180)` neon magenta |
| `P1_GLOW` / `P2_GLOW` | – (new) | translucent halo colours for stone glow |
| `HIGHLIGHT` | gold | `(255,235,120)` soft yellow hover |
| `TEXT` / `TEXT_DIM` | dark | `(235,238,245)` / `(150,158,175)` |
| `ACCENT` | – (new) | `(120,140,255)` button/active accent |

Add font sizes (`FONT_H1`, `FONT_BODY`, `FONT_SMALL`) and widget metrics (button padding, corner radius). All still PM-vetoable.

### 2. Render (`ui/render.py`) — depth + antialiasing + glow

- **Board:** keep `hex_polygon`/Layout. Fill cells with a faint 2-tone (parity of `r+c`) for visible structure; draw borders with `pygame.draw.aalines` (or `gfxdraw.aapolygon`) for smooth edges; draw goal edges as a thicker neon stroke in the owner's colour.
- **Stones:** glow halo (a few translucent circles of decreasing alpha on an `SRCALPHA` surface) + solid core + a small specular highlight dot → "glossy/glowing," not flat.
- **Walls:** amber rounded-cap segments, slightly thicker, with a faint dark outline so they pop on the dark board.
- **HUD:** a real top bar (`PANEL` rect) with: title, current player swatch + label, move count, elapsed timer, and the spinner. Replaces the bottom-left text dump.
- **Winning-chain highlight (closes a known follow-up):** on a win, ask the engine/DSU for the connecting chain and outline those stones in white; on a draw, banner only (already handled).
- All text uses a cached `pygame.font.Font` at the theme sizes, rendered antialiased.

### 3. Widgets (`ui/widgets.py`, NEW, headless) + widget rendering (in `__main__`)

A tiny retained-mode widget set so the menu/result logic is testable without pygame:

- `Button(rect, label, key)` — `hit(pos) -> bool`.
- `Dropdown` or `OptionRow(rect, options, selected_index)` — for opponent choice (4 options) and difficulty (3 options); `OptionRow` (segmented buttons) is simpler than a true dropdown and fits a 3–4 option set.
- `SegmentedControl` for wall config A/B/C/D and human colour P1/P2.
- `TextField` for `tester_id` and `seed` (minimal: capture keystrokes, backspace, digits-only for seed). Seed also gets a "random" button.
- `StarRating(rect, value)` for the 1–5 difficulty rating on the Result screen.

Each widget is a dataclass with a `rect`, current value, and a `hit`/`handle` method that takes an already-decoded click/key and returns the new value. The **renderer** for each lives in `__main__` (pygame), mirroring the existing render/controller split. Widgets hold *model state only*.

### 4. Controller (`ui/controller.py`) — extend, don't rewrite

- `MenuForm` gains: `ai_variant: str` ("uct"|"rave"|"uct_heur"|"heuristic") and `difficulty: str` ("easy"|"medium"|"hard"). The controller maps `(ai_variant, difficulty) -> Player` via a new `build_ui_player()` that delegates to `experiments.players_factory.make_player` with `DIFFICULTY_SIMS = {"easy":100,"medium":500,"hard":2000}` (Heuristic ignores sims). This is the **single wiring point for real opponents**.
- New transitions: `play_again()` (RESULT→PLAY, same form, fresh state/RNG, re-`reset()` the player) and `new_game()`/`back_to_menu()` (RESULT→MENU). `start_game` already resets everything; `play_again` reuses it with the same form.
- Result screen owns the difficulty rating value; on leaving RESULT (Play Again / New Game / Quit) the controller builds a session row via `build_session_row` and the loop calls `append_session_row` (closes the "session CSV not written" follow-up). `ai_variant` recorded is the resolved variant string.

### 5. `__main__.py` — three screens, real widgets, real opponents

- **MENU:** render the widgets; translate pygame mouse/key events into widget `handle` calls; a **Start** button validates (non-empty tester_id, seed parses) and calls `controller.start_game(form)`.
- **PLAY:** unchanged loop, but the opponent is now `controller.form.player` built from the menu (real UCT/RAVE/etc. on the worker thread — the AIWorker/clone/seed determinism path already supports any `Player`).
- **RESULT:** dim + banner + winning chain; render the star rating and the three buttons; clicks drive `play_again`/`new_game`/quit and trigger the session-CSV append.
- Remove `RandomFallbackPlayer` (or keep it only as the `--smoke` default to avoid constructing a heavy MCTS player in the one-frame boot).

## Data flow

`MENU widgets → MenuForm(ai_variant,difficulty,…) → controller.start_game → build_ui_player → make_player` → PLAY loop (`AIWorker` runs the real player on a clone with the seeded RNG) → terminal → RESULT (rating + buttons) → `build_session_row`+`append_session_row` → Play Again (reuse form) / New Game (MENU) / Quit.

## Error handling

- Existing `ai_error` path stays: a player that raises surfaces an on-screen error banner instead of freezing; Result/Menu still reachable.
- Menu validation blocks Start on bad input (empty id, non-integer seed) with an inline hint.
- `BoardGenerationError` from an unlucky seed/wall combo is caught at `start_game` and shown as "couldn't generate a solvable board — try another seed," staying on MENU.
- A 2000-sim ("Hard") move can take seconds; the worker-thread + spinner already keep the window responsive — no change needed.

## Testing

- **Headless, automated (pytest, `SDL_VIDEODRIVER=dummy`):**
  - `widgets`: hit-testing, value changes, seed digit filtering, star rating clamp — pure, no pygame.
  - `controller`: `build_ui_player` returns the right `Player` type per (variant,difficulty) and the right sims; `play_again` resets to a fresh PLAY with the same form; `new_game` returns to MENU; difficulty→sims mapping; session row built on result with correct `ai_variant`/rating.
  - `render`: every draw function (new HUD bar, glowing stones, walls, winning-chain, menu/result widget renderers) runs without raising on a dummy surface — same contract as the current render tests.
- **Manual checklist (visual):** dark-neon look, glow, hover, hard-mode spinner responsiveness, full menu→play→result→play-again loop, session CSV row appended.
- **Smoke:** `python -m hexmcts.ui --smoke` still boots one frame headless (keep it pointed at a cheap default player).

## Risks / notes

- `pixel_to_cell` is an O(n²) nearest-centre scan per call; fine at 81 cells/60fps, leave it.
- Winning-chain extraction needs a small read-only DSU/BFS query on the final state; if the DSU doesn't expose the member set cheaply, a one-off BFS over same-colour neighbours between the two goal edges is acceptable (runs once at terminal, not per frame).
- Keep `controller.py` import-free of pygame so the headless test suite and the experiment code never pull in SDL.
