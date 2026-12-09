"""Statistical machinery validation."""
import numpy as np

from calculations.image_metrics import rmse, cnr
from calculations import fisher_information as fi
from calculations.monte_carlo import (bootstrap_rmse_ci, paired_ratio, holm, classify)


def test_rmse_and_cnr_known_values():
    assert np.isclose(rmse([1, 2, 3], [1, 2, 5]), np.sqrt(4 / 3))
    img = np.zeros((10, 10))
    a = np.zeros_like(img, bool); a[:5] = True
    img[a] = 3.0 + np.tile([0.5, -0.5], 25)
    img[~a] = np.tile([1.0, -1.0], 25)
    expect = 3.0 / np.sqrt(np.var(img[a], ddof=1) + np.var(img[~a], ddof=1))
    assert np.isclose(cnr(img, a, ~a), expect)


def test_fisher_numeric_matches_analytic():
    for d in (0.1, 0.4, 1.0):
        for th in (0.0, np.pi / 2):
            num = fi.fisher_from_probs(lambda x: fi.classical_dic_probs(x, th, 0.9, 0.7), d)
            ana = fi.analytic_classical_dic(d, th, 0.9, 0.7)
            assert abs(num / ana - 1) < 1e-4
            numq = fi.fisher_from_probs(lambda x: fi.noon2_probs(x, th, 0.9, 0.7), d)
            anaq = fi.analytic_noon2_per_pair(d, th, 0.9, 0.7)
            assert abs(numq / anaq - 1) < 1e-4


def test_fisher_loss_outcomes_carry_no_information():
    f_full = fi.fisher_from_probs(lambda x: fi.classical_dic_probs(x, 0.3, 0.9, 0.5), 0.2)
    f_cond = 0.5 * fi.fisher_from_probs(
        lambda x: fi.classical_dic_probs(x, 0.3, 0.9, 1.0)[:2], 0.2)
    assert abs(f_full / f_cond - 1) < 1e-6


def test_noon_heisenberg_scaling_ideal():
    # eta = 1, V = 1: N = 2 per-photon Fisher is 2x the classical per-photon value
    fq = fi.fisher_noon2_per_photon(0.3, [np.pi / 2], 1.0 - 1e-9, 1.0)
    fc = fi.fisher_classical_dic_per_photon(0.3, [np.pi / 2], 1.0 - 1e-9, 1.0)
    assert abs(fq / fc - 2.0) < 1e-3


def test_bootstrap_ci_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        x = rng.normal(0, 1, 100)
        _, lo, hi = bootstrap_rmse_ci(x, B=1000, rng=rng)
        hits += lo <= 1.0 <= hi
    assert 0.88 <= hits / 200 <= 0.99


def test_paired_ratio_detects_difference_and_null():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 100)
    est, lo, hi, p = paired_ratio(0.5 * a, a)
    assert np.isclose(est, 0.5) and hi < 1 and p < 0.01
    b = rng.normal(0, 1, 100)
    c = rng.normal(0, 1, 100)
    est, lo, hi, p = paired_ratio(b, c)
    assert lo < 1 < hi or p > 0.01


def test_holm_known_example():
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_classification_rules():
    assert classify(0.5, 0.85) == "quantum advantage (practical)"
    assert classify(0.8, 0.95) == "quantum advantage"
    assert classify(0.9, 1.1) == "no established difference"
    assert classify(1.05, 1.3) == "classical advantage"
    assert classify(0.5, 0.8, feasible=False) == "infeasible"
    assert classify(0.5, 0.8, holm_sig=False) == "not significant after Holm"
    assert classify(0.5, 0.8, uninformative=True) == "both uninformative"


def test_monte_carlo_convergence_rate():
    rng = np.random.default_rng(2)
    s = [np.std([rng.poisson(10, n).mean() for _ in range(400)]) for n in (25, 100, 400)]
    r = np.array(s[:-1]) / np.array(s[1:])
    assert np.all(np.abs(r - 2.0) < 0.25)
