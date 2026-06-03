"""Results analysis: load CSV, aggregate swap-cancelled win rates, per-hypothesis plots."""
from .aggregate import aggregate_configs
from .load import load_results
from .plots import (
    HypothesisResult,
    plot_h1,
    plot_h2,
    plot_h3,
    plot_h4,
    write_summary,
)

__all__ = [
    "load_results",
    "aggregate_configs",
    "HypothesisResult",
    "plot_h1",
    "plot_h2",
    "plot_h3",
    "plot_h4",
    "write_summary",
]
