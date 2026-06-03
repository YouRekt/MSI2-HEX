from hexmcts.experiments.cli import main
from hexmcts.experiments.configs import ExperimentConfig

SMOKE = [ExperimentConfig("uct_vs_heuristic", "uct", "heuristic", "A", 0, 10, 0, 2)]


def test_cli_run_then_analyze(tmp_path, monkeypatch):
    csv_path = tmp_path / "results.csv"
    plot_dir = tmp_path / "plots"

    # Patch the matrix builder so the CLI smoke run is tiny and fast.
    import hexmcts.experiments.cli as cli_mod
    monkeypatch.setattr(cli_mod, "build_matrix", lambda *a, **k: SMOKE)

    rc = main(["run", "--out", str(csv_path), "--run-seed", "1", "--run-id", "cli-smoke"])
    assert rc == 0
    assert csv_path.exists()
    rows = csv_path.read_text().strip().splitlines()
    assert len(rows) == 1 + 2  # header + 2 swap rows

    # analyze only needs H1's pairing in the fixture; run on what we produced.
    rc2 = main(["analyze", "--in", str(csv_path), "--plots", str(plot_dir)])
    assert rc2 == 0
    assert (plot_dir / "summary.csv").exists()


def test_cli_unknown_command_returns_nonzero(capsys):
    rc = main(["frobnicate"])
    assert rc != 0
