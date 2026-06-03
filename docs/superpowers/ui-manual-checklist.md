# UI Manual Visual Checklist

Automated UI tests only assert the draw functions run without raising (headless, `SDL_VIDEODRIVER=dummy`). Visual correctness and the interactive flow are verified by hand with this checklist.

Run: `python -m pip install -e ".[ui]"` then `python -m hexmcts.ui`.

## Menu screen
- [ ] Dark slate background; widgets legible.
- [ ] Tester-id text field accepts typing; seed field accepts digits only (letters ignored).
- [ ] Opponent segmented control (UCT / RAVE / UCT+heuristic-sim / Heuristic) — selected segment highlighted in accent colour.
- [ ] Difficulty segmented control (Easy / Medium / Hard) selectable.
- [ ] Human-colour (P1 / P2) and wall-set (A / B / C / D) selectable.
- [ ] "Start game" button transitions to the board.
- [ ] A wall layout that can't be generated for the seed keeps you on the menu (no crash).

## Play screen
- [ ] Board: 2-tone hex cells, antialiased borders; goal edges tinted in each player's neon colour.
- [ ] Stones glow (cyan P1 / magenta M2) with a solid core + specular dot.
- [ ] Walls drawn as amber segments on blocked edges.
- [ ] Hover highlight appears on legal empty cells only.
- [ ] HUD bar (top): current-player swatch + label, move count, mm:ss timer.
- [ ] Clicking an empty cell places your stone; illegal/off-board clicks ignored.
- [ ] On the AI's turn the HUD shows an "AI thinking" spinner and the window stays responsive.
- [ ] **Hard (2000 sims)** opponent: a move takes a few seconds but the window does not freeze.
- [ ] Each opponent variant actually plays (UCT/RAVE noticeably stronger than the old random placeholder; Heuristic instant).

## Result screen
- [ ] Board dims; banner reads "Player N wins" on a win, "Draw" when the board fills with no winner (try wall set D).
- [ ] On a win, the connecting chain is outlined in white; on a draw, no chain.
- [ ] 1–5 star difficulty rating is clickable and reflects the chosen value.
- [ ] "Play Again" restarts the same configuration with a fresh board.
- [ ] "New Game" returns to the menu.
- [ ] "Quit" closes the window.
- [ ] After leaving the result screen, exactly one row is appended to `results/ui_sessions.csv` with the chosen `ai_variant`, `human_won`, move count, time, and `difficulty_rating`.

## Reproducibility
- [ ] Same seed + same settings → same wall layout and same AI play.
