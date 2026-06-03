# Experiment Finalization & Hypothesis Verification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. TDD where code changes; runbook steps for the (non-TDD) experiment sweeps. Short imperative commits, NEVER a co-author trailer.

**Goal:** Produce the final, defensible H1–H4 results for the report — record the H4 reframing decision (R9), close the spec §4.1 gap by exercising the fourth algorithm (`uct_heur`), run the full corrected 40-game sweep, generate the official plots + summary, and rewrite the findings report on real data.

**Architecture:** The harness (`configs → sweep → logging → analysis`) is already built and the H3/H4 design defects are fixed and committed. This plan adds one pairing (`uct_heur_vs_uct`) to the matrix and a matching analysis read, documents R9, then *runs* the corrected harness end-to-end (40 games/config, resumable) and turns the preliminary report into a data-backed final report. No engine or UI changes.

**Tech Stack:** Python 3.14, NumPy, pytest, ruff, pandas/matplotlib/seaborn. Reuse existing `build_matrix`, `run_sweep` (resumable on `(run_id, config, game_index, swap)`), `aggregate_configs`, `plot_h*`, `write_summary`.

**Context for the engineer (verified facts, do not re-derive):**
- Sanity (swap-balanced): UCT@300 beats Random 8–0; Heuristic beats Random 8–0; RAVE@500 beats UCT@500 10–0; UCT@2000 beats UCT@500 10–0. **All players are correct.**
- H1 (UCT vs Heuristic) genuinely FAILS — vanilla UCT with *random* playouts is weaker than the wall-aware heuristic. This is the motivation for `uct_heur` (Task 2).
- H3 matrix already fixed: treatment arm is `uct@2000 vs uct@500` (asymmetric). Corrected result: Δ win-rate +0.40, time ratio ~4.2× → PASS.
- H4 already reframed in `plot_h4`: verdict = avg game length shortens ≥10% (B→D); effectiveness reported via draw-rate; mirror-match win-rate excluded (PM Option A).

References: [preliminary findings](../2026-06-03-preliminary-findings.md), [architecture decisions](2026-06-02-architecture-decisions.md is in ../specs/) — exact path `docs/superpowers/specs/2026-06-02-architecture-decisions.md` (R1–R8). The UI overhaul is a **separate** plan: [`2026-06-03-ui-overhaul.md`](2026-06-03-ui-overhaul.md) — not in scope here.

---

## File structure

| File | Change | Responsibility |
|---|---|---|
| `docs/superpowers/specs/2026-06-02-architecture-decisions.md` | modify | add **R9** (H4 reframing rationale) |
| `src/hexmcts/experiments/configs.py` | modify | add `uct_heur_vs_uct` pairing + config (spec §4.1 completeness) |
| `tests/experiments/test_configs.py` | modify | assert the new pairing + that all four algorithms are exercised |
| `src/hexmcts/analysis/plots.py` | modify | add `plot_h5_uct_heur` (UCT+heuristic-sim vs UCT) PASS/FAIL + PNG |
| `tests/analysis/test_plots.py` | modify | test the new plot returns a result + writes a PNG |
| `tests/analysis/fixtures/results_fixture.csv` | modify | add `uct_heur_vs_uct` rows so the fixture exercises the new plot |
| `src/hexmcts/experiments/cli.py` | modify | call `plot_h5_uct_heur` in `analyze` |
| `docs/superpowers/2026-06-03-preliminary-findings.md` | modify → finalize | rewrite on full-sweep data; rename heading to "Findings" |
| `results/results.csv`, `results/plots/*` | generated | official sweep output (gitignored except committed fixtures) |

---

## Task 1: Document R9 — the H4 reframing decision

**Files:** Modify `docs/superpowers/specs/2026-06-02-architecture-decisions.md` (append after the R8 bullet).

- [ ] **Step 1: Append the R9 resolution** (append exactly this bullet at the end of the resolutions list):

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-06-02-architecture-decisions.md
git commit -m "document R9: H4 measures walls via length+draws, not mirror win-rate"
```

## Task 2: Close the spec §4.1 gap — add `uct_heur_vs_uct` to the matrix

Spec §4.1 requires comparing **four** approaches (UCT, RAVE, UCT+heuristic-sim, heuristic). The current matrix never runs `uct_heur`. Add a pairing that pits UCT+heuristic-playouts against vanilla UCT at equal budget (the direct test of whether informed simulations fix the H1 weakness).

**Files:** Modify `src/hexmcts/experiments/configs.py`; modify `tests/experiments/test_configs.py`.

- [ ] **Step 1: Write the failing test** (add to `tests/experiments/test_configs.py`):

```python
def test_matrix_exercises_all_four_algorithms():
    # Spec 4.1: UCT, RAVE, UCT+heuristic-sim, heuristic must all appear in the matrix.
    keys = set()
    for c in build_matrix():
        keys.add(c.player_a_key)
        keys.add(c.player_b_key)
    assert {"uct", "rave", "uct_heur", "heuristic"} <= keys


def test_matrix_contains_uct_heur_vs_uct_at_500():
    rows = [c for c in build_matrix() if c.pairing_id == "uct_heur_vs_uct"]
    assert rows, "uct_heur_vs_uct pairing missing"
    for c in rows:
        assert c.player_a_key == "uct_heur" and c.player_b_key == "uct"
        assert c.sims_a == SIMS_STANDARD and c.sims_b == SIMS_STANDARD
        assert c.wall_set == "A"  # open board isolates the playout-policy delta (like H2)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/experiments/test_configs.py::test_matrix_exercises_all_four_algorithms tests/experiments/test_configs.py::test_matrix_contains_uct_heur_vs_uct_at_500 -v`
Expected: FAIL — `uct_heur` not in keys / pairing missing.

- [ ] **Step 3: Add the pairing + config** (in `src/hexmcts/experiments/configs.py`):

In `PAIRINGS`, add:
```python
    "uct_heur_vs_uct": ("uct_heur", "uct"),  # spec 4.1: 4th algorithm vs baseline UCT
```
In `build_matrix`, after the H2 append, add:
```python
    # Spec 4.1 completeness: UCT with heuristic playouts vs vanilla UCT, both 500 sims,
    # open board (wall set A) so the only variable is the simulation policy.
    configs.append(_config("uct_heur_vs_uct", "A", SIMS_STANDARD, SIMS_STANDARD, games_per_config))
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/experiments/test_configs.py -v`
Expected: PASS (all config tests).

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments/configs.py tests/experiments/test_configs.py
git commit -m "add uct_heur vs uct pairing (spec 4.1: compare all four algorithms)"
```

## Task 3: Add the analysis read + plot for the `uct_heur` comparison

**Files:** Modify `src/hexmcts/analysis/plots.py`; modify `tests/analysis/fixtures/results_fixture.csv`; modify `tests/analysis/test_plots.py`; modify `src/hexmcts/experiments/cli.py`.

- [ ] **Step 1: Add fixture rows** so the test data exercises the new pairing. Append 4 rows to `tests/analysis/fixtures/results_fixture.csv` mirroring the existing `rave_vs_uct` rows' column layout but with `pairing_id=uct_heur_vs_uct`, `player_a_key=uct_heur`, `wall_set=A`, `n_walls=0`, and an `a_score` pattern giving win_rate_A = 0.75 (3 wins + 1 draw over 4 rows, matching how H2's fixture is built). **Read the existing `rave_vs_uct` rows first and copy their exact column order**, changing only `pairing_id`, `player_a_key`, the seed/game_index, and `a_score`/`winner_*` to yield 0.75.

- [ ] **Step 2: Write the failing test** (add to `tests/analysis/test_plots.py`):

```python
def test_h5_uct_heur_writes_png_and_result(tmp_path):
    from hexmcts.analysis.plots import plot_h5_uct_heur
    png, res = plot_h5_uct_heur(_agg(), tmp_path)
    assert isinstance(res, HypothesisResult)
    assert abs(res.statistic - 0.75) < 1e-9   # win_rate_A of uct_heur vs uct in the fixture
    assert Path(png).exists() and Path(png).stat().st_size > 0
```

- [ ] **Step 3: Run to verify it fails**

Run: `python -m pytest tests/analysis/test_plots.py::test_h5_uct_heur_writes_png_and_result -v`
Expected: FAIL — `plot_h5_uct_heur` does not exist.

- [ ] **Step 4: Implement `plot_h5_uct_heur`** (in `src/hexmcts/analysis/plots.py`, mirroring `plot_h2`):

```python
def plot_h5_uct_heur(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    # Spec 4.1 completeness (not a numbered hypothesis): does replacing random playouts with
    # heuristic playouts beat vanilla UCT at equal budget? Reported as win_rate_A vs a 0.55 ref.
    row = _one(agg, pairing_id="uct_heur_vs_uct", sims_a=500, sims_b=500)
    stat = float(row["win_rate_A"])
    threshold = 0.55
    passed = stat >= threshold
    fig, ax = plt.subplots()
    ax.bar(["UCT+heur-sim vs UCT"], [stat], yerr=[float(row["a_score_std"])],
           color="purple", capsize=6)
    ax.axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} ref")
    ax.set_ylim(0, 1)
    ax.set_ylabel("UCT+heuristic-sim win rate (500 sims)")
    ax.set_title("Heuristic playouts vs vanilla UCT @ 500 sims")
    ax.legend()
    path = _save(fig, outdir, "h5_uct_heur_vs_uct.png")
    return path, HypothesisResult(
        "H5", stat, threshold, passed,
        f"UCT+heuristic-sim win_rate vs UCT = {stat:.3f} (ref >= {threshold})",
    )
```

- [ ] **Step 5: Run to verify it passes**

Run: `python -m pytest tests/analysis/test_plots.py -v`
Expected: PASS.

- [ ] **Step 6: Wire it into the CLI** — in `src/hexmcts/experiments/cli.py`, change the import and the analyze loop:

```python
from hexmcts.analysis.plots import plot_h1, plot_h2, plot_h3, plot_h4, plot_h5_uct_heur, write_summary
```
```python
    for fn in (plot_h1, plot_h2, plot_h3, plot_h4, plot_h5_uct_heur):
```

- [ ] **Step 7: Run CLI smoke + commit**

Run: `python -m pytest tests/experiments/test_cli.py -v` (the existing run→analyze test must still pass).
```bash
git add src/hexmcts/analysis/plots.py tests/analysis/test_plots.py tests/analysis/fixtures/results_fixture.csv src/hexmcts/experiments/cli.py
git commit -m "add uct_heur-vs-uct analysis plot and wire into analyze CLI"
```

## Task 4: Run the full corrected sweep (40 games/config)

Not TDD — a runbook step. The sweep is **resumable**: re-running the same command continues from the last written `(run_id, config, game_index, swap)` row, so an interrupted run is safe to restart.

- [ ] **Step 1: Launch the sweep** (long — estimate ~3–6 h on this machine; the H3 2000-sim arm dominates). Prefer running in the background:

Run: `python -m hexmcts.experiments run --out results/results.csv --run-seed 0 --run-id final-40 --games-per-config 40`
Expected stdout on completion: `run_id=final-40 written=<N> skipped(boardgen)=<k> already_present=0 -> results/results.csv`
(`written` ≈ 40 × number_of_configs; expect ~480 with the new pairing.)

- [ ] **Step 2: Sanity-check the CSV** before analyzing:

Run:
```bash
python -c "import pandas as pd; d=pd.read_csv('results/results.csv'); print(len(d),'rows'); print(d['pairing_id'].value_counts())"
```
Expected: all five pairings present (`uct_vs_heuristic`, `rave_vs_uct`, `uct_budget`, `uct_walls`, `uct_heur_vs_uct`), each a multiple of 40.

## Task 5: Generate official plots + summary

- [ ] **Step 1: Run analyze**

Run: `python -m hexmcts.experiments analyze --in results/results.csv --plots results/plots`
Expected stdout: one `[PASS]`/`[FAIL]` line per hypothesis (H1, H2, H3, H4, H5) and `results/plots/summary.csv` written; PNGs for each in `results/plots/`.

- [ ] **Step 2: Record the verdicts** — copy the printed PASS/FAIL lines and `summary.csv` contents into the report (Task 6). Do **not** hand-edit numbers; cite exactly what `analyze` prints.

## Task 6: Finalize the findings report on real data

**Files:** Modify `docs/superpowers/2026-06-03-preliminary-findings.md`.

- [ ] **Step 1: Replace the preliminary numbers** (the N=10 figures) with the 40-game results from `results/plots/summary.csv`. Update: the status line (drop "PRELIMINARY"), the §2 verdict table, the H3 §3 numbers, the H4 §4 numbers (now the committed reframe — cite the length-drop + draw-rate), and add an **H5** subsection (does `uct_heur` close the H1 gap?). Keep §1 (correctness verification) as-is.

- [ ] **Step 2: Update the TL;DR and "next steps"** — strike completed items (H3 fix, H4 reframe, uct_heur arm, full sweep). Leave the human-vs-computer study (spec §4.5, ≥5 testers) and the UI overhaul (separate plan) as the remaining open items.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/2026-06-03-preliminary-findings.md
git commit -m "finalize findings report on full 40-game sweep (H1-H5)"
```

## Task 7: Final verification

- [ ] **Step 1: Whole suite + lint**

Run: `python -m pytest -q` (expect all green, count ≥ prior 189 + new tests) and `python -m ruff check src tests` (expect "All checks passed!").

- [ ] **Step 2: Dispatch a final code-quality review** over the branch diff (per superpowers:requesting-code-review), then finish the branch per superpowers:finishing-a-development-branch.

---

## Self-review notes (coverage check)

- Spec §4.1 (compare four algorithms): Task 2 adds the missing `uct_heur` arm; Task 3 reports it. ✅
- Spec §4.4 metrics (win-%, move time, length, draws, std): H1/H2/H3 use win-% + time; H4 uses length + draws (R9); `a_score_std` already logged for stability. ✅
- H1–H4 verdicts: H1/H2 unchanged; H3 corrected (committed); H4 reframed (committed); all re-run at N=40 in Tasks 4–5. ✅
- No placeholders: every code step shows the code; the two fixture/sweep steps that depend on existing data say exactly which existing rows to copy and which command to run. The fixture edit (Task 3 Step 1) requires reading the current `rave_vs_uct` rows for column order — called out explicitly.
- Open risk: full sweep runtime (Task 4) is hours, dominated by the 2000-sim H3 arm; mitigated by resumability. If wall-clock is a hard limit, `--games-per-config 20` still satisfies the spec's "≥20 independent games per configuration" minimum — note this fallback to the PM before reducing.
