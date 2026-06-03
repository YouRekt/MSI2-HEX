# Preliminary Findings — MCTS on Hex-with-Walls

**Date:** 2026-06-03
**Status:** PRELIMINARY. Coarse run (10 games/config, swap-balanced 5/5, run-seed 0); the final report needs the full 40-game sweep and one experiment-design fix for H4 (see §4).
**Data:** `results/prelim.csv` (110 games) + targeted verification runs below. Reproduce: `python -m hexmcts.experiments run --out results/prelim.csv --games-per-config 10` then `analyze`.

## TL;DR for the PM

**Yes — the engine and all three algorithm families (UCT, RAVE, Heuristic) work correctly, and we will be able to make defensible claims in the final report.** The verification below shows each player is sound. Two of the four hypotheses are already cleanly supported by data; the other two were blocked by *experiment-design* defects, not algorithm bugs. One of those (H3) I have already fixed and re-verified; the other (H4) needs one product decision (§4).

## 1. Correctness verification (do the algorithms actually work?)

Each player was checked against a known-weaker opponent with colours swapped to cancel first-move advantage. A correct player must dominate a random mover.

| Check | Result | Verdict |
|---|---|---|
| UCT@300 vs Random (8 games) | **8–0** | UCT search is sound |
| Heuristic vs Random (8 games) | **8–0** | Heuristic is sound |
| RAVE@500 vs UCT@500 (10 games) | **10–0** | RAVE is sound (and strong) |
| UCT@2000 vs UCT@500 (10 games) | **10–0** | More search budget ⇒ stronger play (search scales correctly) |
| Reproducibility | seeded `Generator` everywhere; 189/189 tests green | A seed fixes walls + playouts (R3/R6/R7) |
| Draws (R8) | observed; rise with walls (0% at 0 walls → 20% at 15) | Walls break the no-draw theorem, as designed |

**Conclusion:** nothing is broken. In particular UCT is *not* buggy — it crushes a random player. Its poor showing against the heuristic (below) is a genuine result, not a defect.

## 2. Hypothesis results (preliminary, 10 games/config)

| Hyp. | Claim | Threshold | Result | Verdict |
|---|---|---|---|---|
| **H1** | UCT beats the heuristic | win-rate ≥ 0.60 | **0.04** | **FAIL (real)** |
| **H2** | RAVE beats UCT @500 | win-rate ≥ 0.55 | **1.00** | **PASS** |
| **H3** | 2000 sims beats 500 sims | Δwin ≥ 0.10 & ≥2× time | see §3 | **PASS after fix** |
| **H4** | Walls shift win-rate & shorten games | Δwin ≥ 0.10 & ≥10% shorter | see §4 | **inconclusive — design issue** |

### H1 — Heuristic > vanilla UCT (a real, reportable finding)

Across all 40 H1 games (wall sets A–D), UCT scored **zero outright wins**; its only non-losses were draws at high wall counts (win-rate 0.00 / 0.00 / 0.05 / 0.10 for A/B/C/D — the non-zero values are entirely from draws counting 0.5).

This is the expected, literature-consistent result, **not a bug**: uniform-random playouts are nearly uninformative on Hex, so vanilla UCT at ≤500 sims plays weakly, whereas the wall-aware shortest-connection-distance heuristic is a strong baseline. **This is exactly the motivation for the enhancements** (RAVE, heuristic-guided playouts). The honest framing for the report: *"vanilla UCT with random rollouts underperforms a domain heuristic on 9×9 Hex; informed simulations are necessary."*

### H2 — RAVE ≫ UCT (clean PASS)

RAVE won 10/10 vs plain UCT at equal budget (win-rate 1.00 ≫ 0.55). AMAF sharing makes far better use of a small simulation budget. Strong, defensible claim. (Larger N will give a tighter estimate, but the direction is unambiguous.)

## 3. H3 — sim budget (was untestable; fixed and now PASSES)

**Defect found:** the original matrix tested H3 with two *symmetric* self-plays — 500-vs-500 **and** 2000-vs-2000. Both have win-rate ≈ 0.5 by construction (identical players), so the win-rate delta is **structurally 0.00** and the hypothesis could never pass regardless of the truth. The time-ratio criterion was fine (measured 4.19×).

**Fix (committed):** the treatment arm now holds the opponent at 500 sims and varies only player A's budget — **2000-vs-500** — so win-rate actually measures the budget effect. (`configs.py`; test `test_matrix_h3_isolates_budget_with_fixed_opponent`.)

**Re-verified result:**

| Arm | win-rate A |
|---|---|
| UCT@500 vs UCT@500 (baseline) | 0.60 (6–4; ≈0.5 within noise at N=10) |
| UCT@2000 vs UCT@500 (treatment) | **1.00 (10–0)** |
| **Δ** | **+0.40** (need ≥ 0.10) ✅ |

Time ratio ≈ 4.2× (need ≥ 2×) ✅. **H3 now passes on both criteria.** More search budget clearly produces stronger play.

## 4. H4 — walls (needs one product decision)

H4 currently uses **symmetric** UCT@500 self-play across wall sets A–D. Two problems, one fixable by us and one needing your call:

1. **Win-rate sub-criterion is ill-posed.** Symmetric self-play is ≈0.5 at every wall count by construction (measured: 0.50 at A, B, C, D), so "walls shift win-rate by ≥0.10" can never be observed this way. This is the same structural issue as H3.
2. **The move-count direction is contradicted by the data.** H4 predicts walls *shorten* games by ≥10%. Observed `mean_move_count`: **A(0)=41, B(5)=52, C(10)=49, D(15)=49** — games get *longer* from 0→5 walls, then plateau (B→D drop is only 5.4%). Walls make connecting *harder*, so games run longer and end in draws more often (`draw_rate` 0% → 20%), rather than shorter.

**What the walls data actually shows (and we can report):** more walls ⇒ **longer games + more draws**, not shorter games. That is a real, defensible finding — it just isn't what H4 was phrased to predict.

**Decision needed (final report):** reframe H4 to its measurable, true effects — **(a)** draw-rate rises with walls, **(b)** game length rises then plateaus — and **either** drop the win-rate sub-claim **or** re-aim it at an asymmetric pairing (e.g. heuristic-vs-UCT across walls, testing whether wall-awareness widens the heuristic's edge as walls increase). My recommendation: report (a)+(b) as the H4 result and fold the "who wins as walls change" question into H1's per-wall breakdown (which already varies the opponent).

## 5. What this means for the final report

- **Can we say something? Yes, with confidence.** Engine + UCT + RAVE + Heuristic are all verified correct and reproducible.
- **Clean stories ready now:** H1 (heuristic beats vanilla UCT — motivates informed playouts), H2 (RAVE beats UCT), H3 (budget scales strength — fixed).
- **Open item:** H4 phrasing (§4) — one product decision.
- **Caveat:** all win-rates above are from **N=10/config**; headline numbers (8–0, 10–0, 0.04) are directionally solid but the final report should use the full **40 games/config** sweep (`--games-per-config 40`, ~hours) for tight estimates and the official PASS/FAIL plots.

### Recommended next steps
1. (Done) H3 matrix fix + test.
2. PM decision on H4 framing (§4); implement the chosen reframe.
3. Run the full 40-game sweep with the corrected matrix → official `results/` plots + `summary.csv`.
4. (Optional but recommended for a stronger story) add a `uct_heur` arm (UCT with heuristic playouts) vs vanilla UCT to show informed simulations close the H1 gap.
