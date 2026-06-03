"""CLI entry point: `python -m hexmcts.experiments run|analyze`."""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import uuid

from hexmcts.analysis.aggregate import aggregate_configs
from hexmcts.analysis.load import load_results
from hexmcts.analysis.plots import (
    plot_h1,
    plot_h2,
    plot_h3,
    plot_h4,
    plot_h5_uct_heur,
    write_summary,
)

from .configs import build_matrix
from .sweep import run_sweep

DEFAULT_CSV = "results/results.csv"
DEFAULT_PLOTS = "results/plots"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _default_run_id() -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _cmd_run(args: argparse.Namespace) -> int:
    matrix = build_matrix(games_per_config=args.games_per_config)
    run_id = args.run_id or _default_run_id()
    summary = run_sweep(
        matrix,
        run_seed=args.run_seed,
        run_id=run_id,
        git_sha=_git_sha(),
        out_path=args.out,
    )
    print(
        f"run_id={run_id} written={summary.games_written} "
        f"skipped(boardgen)={summary.games_skipped} "
        f"already_present={summary.games_already_present} -> {args.out}"
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    df = load_results(args.infile)
    agg = aggregate_configs(df)
    results = []
    for fn in (plot_h1, plot_h2, plot_h3, plot_h4, plot_h5_uct_heur):
        try:
            _, res = fn(agg, args.plots)
            results.append(res)
        except ValueError as exc:
            print(f"[SKIP] {fn.__name__}: {exc}")
    if results:
        write_summary(results, args.plots)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hexmcts.experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the experiment sweep, appending CSV rows")
    p_run.add_argument("--out", default=DEFAULT_CSV)
    p_run.add_argument("--run-seed", type=int, default=0)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--games-per-config", type=int, default=40)
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="aggregate the CSV and write plots + summary")
    p_an.add_argument("--in", dest="infile", default=DEFAULT_CSV)
    p_an.add_argument("--plots", default=DEFAULT_PLOTS)
    p_an.set_defaults(func=_cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # argparse exits non-zero on unknown command/bad args; surface as return code.
        return int(exc.code) if exc.code is not None else 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
