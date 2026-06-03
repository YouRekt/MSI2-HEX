# tests/players/test_rave_stats.py
import numpy as np
import pytest

from hexmcts.players.uct_rave import RaveNode, beta


def test_beta_zero_when_no_amaf_samples():
    assert beta(n=10, n_amaf=0, k=1000) == 0.0


def test_beta_one_when_no_real_visits():
    assert beta(n=0, n_amaf=5, k=1000) == 1.0


def test_beta_both_zero_is_zero():
    assert beta(n=0, n_amaf=0, k=1000) == 0.0


def test_beta_k_zero_collapses_to_uct():
    assert beta(n=3, n_amaf=50, k=0) == 0.0
    assert beta(n=1, n_amaf=1, k=0) == 0.0


def test_beta_matches_silver_minimum_mse_form():
    n, n_amaf, k = 7, 12, 1000
    expected = n_amaf / (n + n_amaf + (4.0 * n * n_amaf) / k)
    assert beta(n=n, n_amaf=n_amaf, k=k) == pytest.approx(expected)


def test_beta_decays_to_zero_as_real_visits_grow():
    k = 1000
    n_amaf = 50
    betas = [beta(n=n, n_amaf=n_amaf, k=k) for n in (1, 10, 100, 1000, 10000, 100000)]
    assert all(b1 >= b2 for b1, b2 in zip(betas, betas[1:], strict=False))
    assert betas[-1] < 0.01


def test_beta_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(0, 5000))
        n_amaf = int(rng.integers(0, 5000))
        b = beta(n=n, n_amaf=n_amaf, k=1000)
        assert 0.0 <= b <= 1.0


def test_rave_node_amaf_update_and_means():
    node = RaveNode(untried_moves=[10, 20, 30])
    node.amaf_update(20, 1.0)
    node.amaf_update(20, 0.0)
    node.amaf_update(10, 1.0)
    assert node.n_amaf[20] == 2
    assert node.w_amaf[20] == pytest.approx(1.0)
    assert node.q_amaf(20) == pytest.approx(0.5)
    assert node.n_amaf[10] == 1
    assert node.q_amaf(10) == pytest.approx(1.0)
    assert node.n_amaf[30] == 0
    assert node.q_amaf(30) == 0.0


def test_rave_node_real_update_and_means():
    node = RaveNode(untried_moves=[10, 20])
    node.real_update(10, 1.0)
    node.real_update(10, 0.0)
    assert node.n[10] == 2
    assert node.w[10] == pytest.approx(1.0)
    assert node.q(10) == pytest.approx(0.5)
    assert node.q(20) == 0.0
