"""One plot function per hypothesis: writes a PNG and returns a PASS/FAIL HypothesisResult.

matplotlib uses the non-interactive Agg backend (set before pyplot import) so plotting works
headless in CI. Thresholds come straight from the design doc:
  H1: UCT win_rate_A >= 0.60 vs heuristic.
  H2: RAVE win_rate_A >= 0.55 vs UCT at 500 sims.
  H3: sims 500->2000 raises win-rate by >= 0.10 AND >= 2x avg move time.
  H4: walls 5->15 shorten avg game length by >= 10% (verdict); effectiveness change
      reported via draw-rate -- the uct_walls mirror match has no meaningful win-rate (R9).

Draw handling (R8): win_rate_A = mean(a_score); draws contribute 0.5 to the rate rather than
being omitted or counted as losses. draw_rate (mean(is_draw) per config) is shown in the plot
subtitle where relevant (especially H4 at wall set D where draws are most likely at ~15 walls).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme()


class HypothesisResult(NamedTuple):
    hypothesis: str
    statistic: float
    threshold: float
    passed: bool
    detail: str


def _one(agg: pd.DataFrame, **filt) -> pd.Series:
    sub = agg
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    if len(sub) != 1:
        raise ValueError(f"expected exactly one config row for {filt}, got {len(sub)}")
    return sub.iloc[0]


def _save(fig, outdir: str | os.PathLike[str], name: str) -> str:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_h1(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    rows = agg[agg["pairing_id"] == "uct_vs_heuristic"].sort_values("wall_set")
    overall = float(rows["win_rate_A"].mean())
    threshold = 0.60
    passed = overall >= threshold
    # win_rate_A = mean(a_score); draws count as 0.5.
    draw_info = f"  draw_rate: {rows.set_index('wall_set')['draw_rate'].to_dict()}"

    fig, ax = plt.subplots()
    ax.bar(rows["wall_set"], rows["win_rate_A"], color="steelblue")
    ax.axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} target")
    ax.set_ylim(0, 1)
    ax.set_xlabel("wall set")
    ax.set_ylabel("UCT win rate vs heuristic (draws=0.5)")
    ax.set_title("H1: UCT vs heuristic")
    ax.legend()
    path = _save(fig, outdir, "h1_uct_vs_heuristic.png")
    return path, HypothesisResult(
        "H1", overall, threshold, passed,
        f"UCT win_rate (mean over wall sets) = {overall:.3f} (target >= {threshold}){draw_info}",
    )


def plot_h2(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    row = _one(agg, pairing_id="rave_vs_uct", sims_a=500, sims_b=500)
    stat = float(row["win_rate_A"])
    threshold = 0.55
    passed = stat >= threshold

    fig, ax = plt.subplots()
    ax.bar(["RAVE vs UCT"], [stat], yerr=[float(row["a_score_std"])], color="seagreen", capsize=6)
    ax.axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} target")
    ax.set_ylim(0, 1)
    ax.set_ylabel("RAVE win rate (500 sims)")
    ax.set_title("H2: RAVE vs UCT @ 500 sims")
    ax.legend()
    path = _save(fig, outdir, "h2_rave_vs_uct.png")
    return path, HypothesisResult(
        "H2", stat, threshold, passed,
        f"RAVE win_rate = {stat:.3f} (target >= {threshold})",
    )


def plot_h3(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    low = _one(agg, pairing_id="uct_budget", sims_a=500)
    high = _one(agg, pairing_id="uct_budget", sims_a=2000)
    win_delta = float(high["win_rate_A"]) - float(low["win_rate_A"])
    time_ratio = (
        float(high["avg_a_move_time_s"]) / float(low["avg_a_move_time_s"])
        if low["avg_a_move_time_s"] > 0
        else float("inf")
    )
    win_thresh, time_thresh = 0.10, 2.0
    passed = win_delta >= win_thresh and time_ratio >= time_thresh

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["500", "2000"], [low["win_rate_A"], high["win_rate_A"]], color="indigo")
    axes[0].set_title(f"win rate (delta {win_delta:+.2f}, need >= {win_thresh})")
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("sims/move")
    axes[1].bar(["500", "2000"], [low["avg_a_move_time_s"], high["avg_a_move_time_s"]],
                color="darkorange")
    axes[1].set_title(f"avg move time (ratio {time_ratio:.1f}x, need >= {time_thresh})")
    axes[1].set_xlabel("sims/move")
    fig.suptitle("H3: budget 500 -> 2000")
    path = _save(fig, outdir, "h3_budget.png")
    return path, HypothesisResult(
        "H3", win_delta, win_thresh, passed,
        f"win-rate delta = {win_delta:+.3f} (>= {win_thresh}); "
        f"time ratio = {time_ratio:.2f}x (>= {time_thresh})",
    )


def plot_h4(agg: pd.DataFrame, outdir: str | os.PathLike[str]) -> tuple[str, HypothesisResult]:
    # H4 framing (PM decision 2026-06-03, see architecture decisions R9): "skuteczność" in the
    # spec is broader than win-%, and the uct_walls pairing is a mirror match (UCT vs UCT) whose
    # win-rate is ~0.5 at every wall count by construction -- it cannot show a wall effect. So the
    # verdict hinges on the spec's concrete, measurable clause: average game length shortens by
    # >= 10% from 5 (B) to 15 (D) walls. The algorithms' "effectiveness" change is reported
    # descriptively via the draw-rate (a behavioural effect of walls), not a mirror-match win-rate.
    rows = agg[agg["pairing_id"] == "uct_walls"].sort_values("wall_set")
    b = _one(rows, pairing_id="uct_walls", wall_set="B")
    d = _one(rows, pairing_id="uct_walls", wall_set="D")
    move_drop = (
        (float(b["mean_move_count"]) - float(d["mean_move_count"])) / float(b["mean_move_count"])
        if b["mean_move_count"] > 0
        else 0.0
    )
    drop_thresh = 0.10
    passed = move_drop >= drop_thresh
    draw_rate_b, draw_rate_d = float(b["draw_rate"]), float(d["draw_rate"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(rows["wall_set"], rows["mean_move_count"], color="brown")
    axes[0].set_title(f"mean game length (B->D drop {move_drop:.0%}, need >= {drop_thresh:.0%})")
    axes[0].set_xlabel("wall set")
    axes[1].plot(rows["wall_set"], rows["draw_rate"], marker="o", color="teal")
    axes[1].set_title(f"draw rate across walls (B={draw_rate_b:.0%} -> D={draw_rate_d:.0%})")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("wall set")
    fig.suptitle("H4: walls 5 -> 15 (effectiveness via length + draws, not mirror win-rate)")
    path = _save(fig, outdir, "h4_walls.png")
    return path, HypothesisResult(
        "H4", move_drop, drop_thresh, passed,
        f"game-length drop B->D = {move_drop:.1%} (>= {drop_thresh:.0%}); "
        f"draw_rate B={draw_rate_b:.2%} -> D={draw_rate_d:.2%} "
        f"(effectiveness reported via length + draws; mirror-match excluded)",
    )


def plot_h5_uct_heur(
    agg: pd.DataFrame, outdir: str | os.PathLike[str]
) -> tuple[str, HypothesisResult]:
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


def write_summary(
    results: list[HypothesisResult], outdir: str | os.PathLike[str]
) -> str:
    """Write results/summary.csv and print one PASS/FAIL line per hypothesis."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {
                "hypothesis": r.hypothesis,
                "statistic": r.statistic,
                "threshold": r.threshold,
                "result": "PASS" if r.passed else "FAIL",
                "detail": r.detail,
            }
            for r in results
        ]
    )
    path = out / "summary.csv"
    frame.to_csv(path, index=False)
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        print(f"[{verdict}] {r.hypothesis}: {r.detail}")
    return str(path)
