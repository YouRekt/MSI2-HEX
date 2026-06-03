# UI Overhaul Implementation Plan — dark-neon theme, opponent selection, replay flow

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. TDD throughout: failing test → minimal impl → pass → short imperative commit (NEVER add a co-author trailer).

**Goal:** Turn the minimal tested UI into a polished human-study tool: a **dark-neon** look (glowing stones, antialiased board, real HUD bar, winning-chain highlight), an interactive **Menu** that selects the AI opponent (UCT / RAVE / UCT+HeuristicSim / Heuristic) and a **difficulty** (Easy/Medium/Hard → 100/500/2000 sims), and a **Result** screen with a 1–5 difficulty rating and **Play Again / New Game / Quit**. The live loop wires the **real** players (via `experiments.players_factory.make_player`) and writes one row per game to `results/ui_sessions.csv`.

**Architecture:** Keep the existing split. `controller.py` stays pure/headless (no pygame import). Add a headless `widgets.py` (model-only buttons / segmented controls / text field / star rating) so menu+result interaction is unit-testable. `theme.py` is rewritten to a dark-neon palette but keeps every constant name `render`/tests already import. `render.py` gains depth (glow, antialiasing, HUD bar, winning-chain) and widget-draw helpers. `__main__.py` grows MENU/PLAY/RESULT handling, translating pygame events into widget/controller calls and running the real opponent on the existing `AIWorker` thread.

**Draw handling (unchanged, R8):** `is_terminal()` ends the loop on a win *or* full board; `winner()` is `None` on a draw; Result shows "Draw" and skips the chain highlight; the session row stores `winner=0`, `human_won=False` on a draw.

References: [UI overhaul design](../specs/2026-06-03-ui-overhaul-design.md), [original pygame UI design](../specs/2026-06-02-pygame-ui-design.md), [architecture decisions](../specs/2026-06-02-architecture-decisions.md). Reuse: `experiments.players_factory.make_player`, `ui.session.build_session_row/append_session_row`, `ui.layout.Layout`, `ui.controller.AIWorker`.

**Tech Stack:** Python 3.14, pygame-ce, NumPy seeded `Generator`, pytest, ruff. All UI tests headless via `SDL_VIDEODRIVER=dummy` (already set in `tests/ui/conftest.py`).

**Headless rule:** `controller.py` and `widgets.py` MUST NOT import pygame. All pygame stays in `render.py` and `__main__.py`. Widget rendering helpers live in `render.py`; widget *state/logic* lives in `widgets.py`.

---

## Task 1: Dark-neon theme

**Files:** rewrite `src/hexmcts/ui/theme.py`; add `tests/ui/test_theme.py`.

- [ ] **Step 1 — failing test:** assert the public constants exist and have the right *shape* (not exact RGB, which is PM-vetoable): `BG`, `PANEL`, `CELL_FILL`, `CELL_FILL_ALT`, `HEX_BORDER`, `WALL`, `P1_COLOR`, `P2_COLOR`, `P1_GLOW`, `P2_GLOW`, `HIGHLIGHT`, `TEXT`, `TEXT_DIM`, `ACCENT` are 3- or 4-tuples of ints in 0–255; `DIM_OVERLAY` is RGBA (len 4); `player_color(1)==P1_COLOR`, `player_color(2)==P2_COLOR`; font sizes `FONT_H1 > FONT_BODY >= FONT_SMALL > 0`; widget metrics `BTN_RADIUS >= 0`, `BTN_PAD > 0` exist. Keep `WINDOW_W/H`, `HEX_SIZE`, `FPS`, `STONE_INSET`, the width constants.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:** rewrite the palette to the dark-neon values in the design doc (deep-slate `BG`, cyan `P1`, magenta `P2`, amber `WALL`, glow colours, new `PANEL`/`CELL_FILL_ALT`/`ACCENT`/`TEXT_DIM`, font + widget metrics). Keep `player_color`.
- [ ] **Step 4:** tests + `ruff check`; commit `dark-neon theme palette`.

## Task 2: Headless widgets model

**Files:** create `src/hexmcts/ui/widgets.py`; create `tests/ui/test_widgets.py`.

No pygame import. Each widget is a dataclass holding a `rect=(x,y,w,h)` and current value, with pure methods that take already-decoded input.

- [ ] **Step 1 — failing tests:**
  - `Button(rect, label, key)`: `hit((x,y))` true inside rect, false outside.
  - `SegmentedControl(rect, options, index)`: `click((x,y))` returns the option index under the x-position (evenly split across width); value unchanged when clicked outside.
  - `StarRating(rect, value=0)`: `click` sets value 1–5 by x-position; `value` clamps to 0–5.
  - `TextField(rect, text="", digits_only=False)`: `key("5")` appends, `key("backspace")` deletes last, non-digits ignored when `digits_only`.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:** minimal dataclasses + geometry math (segment width = `w/len(options)`, star index = `int((x-rx)/(w/5))+1` clamped). Pure functions, no rendering.
- [ ] **Step 4:** tests + ruff; commit `headless ui widgets model`.

## Task 3: Difficulty→player wiring in the controller

**Files:** edit `src/hexmcts/ui/controller.py`; edit `tests/ui/test_controller.py`.

- [ ] **Step 1 — failing tests:**
  - `DIFFICULTY_SIMS == {"easy":100, "medium":500, "hard":2000}`.
  - `build_ui_player("uct","hard")` is a `UCTPlayer` with `simulations==2000`; `("rave","medium")` → `UCTRavePlayer` 500; `("uct_heur","easy")` → `UCTHeuristicSimPlayer` 100; `("heuristic","hard")` → `HeuristicPlayer` (difficulty ignored).
  - `MenuForm` accepts `ai_variant` and `difficulty`; `start_game` uses `form.player` if provided, else builds it from `(ai_variant, difficulty)` via `build_ui_player`.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:** add `DIFFICULTY_SIMS`, `build_ui_player(variant, difficulty)` delegating to `experiments.players_factory.make_player(variant, sims=DIFFICULTY_SIMS[...])` (heuristic ignores sims). Add `ai_variant: str = "uct"`, `difficulty: str = "medium"` fields to `MenuForm` (keep `player` optional for tests/smoke). `start_game`: `self.form.player = form.player or build_ui_player(form.ai_variant, form.difficulty)` before reset. Keep import of `make_player` inside the function to avoid pulling experiment deps at module import if undesired (verify no cycle; top-level import is fine since experiments doesn't import ui).
- [ ] **Step 4:** tests + ruff; commit `wire real opponents + difficulty into controller`.

## Task 4: Replay / new-game transitions + session row on result

**Files:** edit `src/hexmcts/ui/controller.py`; edit `tests/ui/test_controller.py`.

- [ ] **Step 1 — failing tests:**
  - `play_again()` from RESULT returns to PLAY with `n_moves==0`, fresh `state` (empty board, same seed/walls), screen PLAY, same `form`.
  - `new_game()` from RESULT sets screen MENU.
  - Result holds a `difficulty_rating` (default 0); `set_rating(k)` stores 1–5.
  - `finish_session_row()` returns a dict built via `build_session_row` with the resolved `ai_variant`, the rating, move count, elapsed time, and correct draw handling (winner=0/human_won False on a `winner()` None).
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:** `play_again` calls `start_game(self.form)` (already resets state/RNG/player). `new_game`/`back_to_menu` → `Screen.MENU`. Add `difficulty_rating` + `set_rating` (clamp 1–5). `finish_session_row` calls `session.build_session_row(state=self.state, tester_id=form.tester_id, seed=form.seed, wall_config=form.wall_config, ai_variant=form.ai_variant, human_player=form.human_player, n_moves=self.n_moves, game_time_s=self.elapsed_s, difficulty_rating=self.difficulty_rating)`. The loop (Task 6) calls `append_session_row` once when leaving RESULT.
- [ ] **Step 4:** tests + ruff; commit `replay/new-game transitions + session row`.

## Task 5: Polished render — glow stones, AA board, HUD bar, widgets, winning chain

**Files:** edit `src/hexmcts/ui/render.py`; edit `tests/ui/test_render.py`.

All visual correctness is the manual checklist; tests assert the draw fns **run without raising** on a dummy `Surface` (same contract as existing render tests).

- [ ] **Step 1 — failing tests (run-without-raise on dummy surface):**
  - `draw_board` (2-tone cells + AA borders + neon goal edges), `draw_stones` (glow halo + core + specular), `draw_walls` (amber), `draw_hud_bar` (PANEL rect + player swatch + moves + timer + spinner) run.
  - `draw_winning_chain(surf, layout, state, chain)` runs for a non-empty chain and for an empty list.
  - `draw_menu(surf, fonts, widgets_dict)` and `draw_result(surf, fonts, state, rating, buttons)` run.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:**
  - Stones: build an `SRCALPHA` surface, blit 2–3 decreasing-alpha glow circles in `P*_GLOW`, then solid core in `P*_COLOR`, then a small light specular dot.
  - Board: alternate `CELL_FILL`/`CELL_FILL_ALT` by `(r+c)%2`; borders via `pygame.draw.aalines`; goal edges thicker neon strokes (reuse `_draw_goal_borders`).
  - HUD: top `PANEL` bar; cached fonts at theme sizes; current-player colour swatch + label, moves, `mm:ss` timer, spinner when `ai_pending`.
  - `draw_winning_chain`: outline each move in the chain white; no-op on empty.
  - `draw_menu`/`draw_result`: render the widget rects (segmented controls, buttons, text fields, star rating) using theme colours; highlight the selected segment with `ACCENT`.
- [ ] **Step 4:** tests + ruff; commit `polished dark-neon render + widgets + winning chain`.

## Task 6: Winning-chain extraction (read-only engine query)

**Files:** add a helper (prefer `src/hexmcts/ui/render.py` or a small `ui/chain.py`); add `tests/ui/test_chain.py`.

- [ ] **Step 1 — failing test:** on a wall-free board where P1 fills column-free a known connected top↔bottom path, `winning_chain(state)` returns a list of that winner's `Move`s spanning their two goal edges; returns `[]` when `winner()` is None.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:** read-only BFS over the winner's stones using `engine` neighbours (respecting walls — reuse `state.neighbors`), from the winner's start goal edge to the end goal edge; return the path (or all stones in the connecting component is acceptable for highlighting). Runs once at terminal, never per frame. Do not re-derive geometry — use engine neighbours.
- [ ] **Step 4:** tests + ruff; commit `winning-chain extraction`.

## Task 7: Interactive `__main__` — MENU/PLAY/RESULT, real opponents, session CSV

**Files:** rewrite `src/hexmcts/ui/__main__.py`; extend `tests/ui/test_smoke.py`.

- [ ] **Step 1 — failing tests (headless):**
  - `--smoke` still boots one frame, exit 0 (default to a cheap player so smoke stays fast — Heuristic or a tiny RandomFallback).
  - A new `--smoke-menu` (or a unit test calling the menu render path) renders the MENU screen one frame without raising.
- [ ] **Step 2:** run, confirm fail.
- [ ] **Step 3 — impl:**
  - Build the MENU widgets (tester_id `TextField`, seed `TextField` digits-only + randomize button, opponent `SegmentedControl` of 4, difficulty `SegmentedControl` of 3, human-colour `SegmentedControl` P1/P2, wall-config `SegmentedControl` A/B/C/D, Start `Button`).
  - MENU: route mouse/key events to widgets; Start validates (non-empty id, integer seed) then `controller.start_game(MenuForm(...))` (no `player` → controller builds the real one). Catch `BoardGenerationError` → inline message, stay on MENU.
  - PLAY: unchanged worker loop, but opponent is `controller.form.player` (the real MCTS player). Spinner already keeps Hard responsive.
  - RESULT: dim + banner + `draw_winning_chain(winning_chain(state))`; star rating + Play Again / New Game / Quit buttons. On a button: append the session row once (`append_session_row(DEFAULT_RESULTS_PATH, controller.finish_session_row())`), then `play_again()` / `new_game()` / set running False.
  - Remove the module-level `RandomFallbackPlayer` from the live default (keep only as smoke default).
- [ ] **Step 4:** tests + ruff; commit `interactive menu/result screens with real opponents + session csv`.

## Task 8: Manual visual checklist + docs

**Files:** add `docs/superpowers/ui-manual-checklist.md` (or extend the existing UI follow-ups note); update `CLAUDE.md` "Known follow-ups (UI)" to mark these closed.

- [ ] Manual run `python -m hexmcts.ui`: dark-neon board renders; stones glow cyan/magenta; hover highlight; walls amber; HUD bar shows player/moves/timer; pick each opponent + difficulty; Hard (2000) move keeps window responsive (spinner); win shows white chain; draw shows "Draw"; Play Again resets; New Game returns to menu; a row is appended to `results/ui_sessions.csv` with the chosen `ai_variant` + rating.
- [ ] Update `CLAUDE.md`: remove the four "still needs" UI follow-ups now delivered (form widgets, real opponents, `append_session_row` wiring, winning-chain highlight).
- [ ] Commit `manual ui checklist + close UI follow-ups`.

---

## Final review

After all tasks: run the whole suite (`python -m pytest -q`), `ruff check src tests`, dispatch a final code-quality review over the branch diff, then finish the branch per superpowers:finishing-a-development-branch.
