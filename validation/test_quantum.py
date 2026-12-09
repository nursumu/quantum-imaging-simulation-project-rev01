"""Quantum channel validation (Ch3 state, Schmidt, entanglement, loss, coincidences)."""
import numpy as np
import pytest

from quantum.biphoton_state import (BiphotonParams, psi_1d, reduced_state_numeric,
                                    reduced_state_gsm, gsm_parameters)
from quantum.schmidt_decomposition import schmidt, schmidt_number, analytic_schmidt_number, entanglement_entropy
from quantum.entanglement import diagnostics, product_state_like, qutip_entropy_check
from quantum.joint_probability import (gsm_marginal, partially_coherent_exact, both_marginal,
                                       both_exact_small)
from quantum.coincidence_detection import simulate_time_tags, window_efficiency
from calculations.photon_statistics import pair_detection_probs


def test_biphoton_normalisation():
    psi = psi_1d(256, 51.2, BiphotonParams(10.0, 1.0))
    assert abs(np.sum(np.abs(psi) ** 2) - 1) < 1e-12
    P = np.abs(psi) ** 2
    assert abs(P.sum() - 1) < 1e-12


def test_schmidt_weights_and_analytic_number():
    p = BiphotonParams(3.0, 1.0)
    psi = psi_1d(512, 51.2, p)
    lam, U, V = schmidt(psi)
    assert abs(lam.sum() - 1) < 1e-10
    K = schmidt_number(lam)
    assert abs(K / analytic_schmidt_number(3.0, 1.0) - 1) < 0.01
    # reconstruction from modes
    rec = (U * np.sqrt(lam)) @ V.T
    phase = np.vdot(rec.ravel(), psi.ravel())
    assert abs(abs(phase) - 1) < 1e-8


def test_product_state_is_separable():
    psi = psi_1d(128, 51.2, BiphotonParams(5.0, 1.0))
    prod = product_state_like(psi)
    d = diagnostics(prod, 51.2 / 128)
    assert d["separable_pure"]
    # a Gaussian product state saturates the bound: allow discretisation error
    assert d["epr_product"] >= 1.0 - 1e-3


def test_epr_witness_detects_entanglement():
    psi = psi_1d(256, 51.2, BiphotonParams(8.0, 1.0))
    d = diagnostics(psi, 51.2 / 256)
    assert d["epr_entangled"] and d["schmidt_number"] > 1.5


def test_qutip_entropy_matches_schmidt():
    psi = psi_1d(24, 12.0, BiphotonParams(2.0, 0.8))
    lam, _, _ = schmidt(psi)
    assert abs(qutip_entropy_check(psi) - entanglement_entropy(lam)) < 1e-8


def test_reduced_state_matches_gsm_analytic():
    p = BiphotonParams(3.0, 0.8)
    n, fov = 256, 51.2
    Jn = reduced_state_numeric(psi_1d(n, fov, p))
    Jn = Jn / np.trace(Jn).real
    Ja = reduced_state_gsm(n, fov, p)
    assert np.max(np.abs(Jn - Ja)) / np.max(np.abs(Ja)) < 0.01


def _small_object(n, fov):
    x = (np.arange(n) - n / 2) * fov / n
    X, Y = np.meshgrid(x, x)
    T = 1 - 0.15 * (np.hypot(X - 1, Y) < 1.0)
    phi = 0.8 * np.exp(-((X + 1) ** 2 + (Y - 1.5) ** 2) / 2)
    return np.sqrt(T) * np.exp(1j * phi), np.hypot(X, Y) < 3


def test_heralded_marginal_tilt_sum_vs_bruteforce():
    """Low-rank-free GSM tilt sum vs exact partially coherent imaging (small grid)."""
    n, fov = 24, 9.6
    t, _ = _small_object(n, fov)
    p = BiphotonParams(1.2, 0.6)
    Ie = partially_coherent_exact(t, fov, 0.81, 0.4, p)
    Ia, _ = gsm_marginal(t, fov, 0.81, 0.4, p, frac=0.99999)
    assert np.max(np.abs(Ia / Ia.sum() - Ie / Ie.sum())) / np.max(Ie / Ie.sum()) < 0.03


@pytest.mark.slow
def test_both_mode_semianalytic_vs_exact_4d():
    """Optimised full-resolution 'both' marginal vs exact 4-D amplitude (64^4)."""
    n, fov = 64, 25.6
    t, m = _small_object(n, fov)
    p = BiphotonParams(2.0, 1.0)
    Ce = both_exact_small(t, fov, 0.81, 0.4, p, idler_pupil=True)
    Ca, _ = both_marginal(t, fov, 0.81, 0.4, p, frac=0.99999)
    assert np.max(np.abs(Ca - Ce)[m]) / np.max(Ce[m]) < 0.015


def test_eta_squared_scaling_and_outcome_probabilities():
    for eta in (0.1, 0.3, 0.5, 0.7, 0.9):
        pr = pair_detection_probs(eta, eta)
        assert abs(pr["both"] - eta**2) < 1e-15
        assert abs(sum(pr.values()) - 1) < 1e-15
    pr = pair_detection_probs(0.6, 0.8, Ts=0.9)
    assert abs(pr["both"] - 0.6 * 0.9 * 0.8) < 1e-15


def test_eta_squared_scaling_monte_carlo():
    rng = np.random.default_rng(0)
    n = 400000
    c = [np.sum((rng.random(n) < e) & (rng.random(n) < e)) for e in (0.4, 0.8)]
    assert abs(c[0] / c[1] - 0.25) < 0.01


def test_accidental_rate_time_tags():
    rng = np.random.default_rng(1)
    r = simulate_time_tags(pair_rate=2e4, eta_s=0.5, eta_i=0.5, bg_s=2e5, bg_i=2e5, T=2.0,
                           window_ns=5.0, jitter_ns=0.3, rng=rng)
    assert abs(r["accidental"] - r["acc_pred"]) < 4 * np.sqrt(r["acc_pred"])
    assert abs(r["true"] - r["true_pred"]) < 4 * np.sqrt(r["true_pred"])


def test_window_efficiency_limits():
    assert window_efficiency(10.0, 0.0) == 1.0
    assert window_efficiency(10.0, 0.1) > 0.999
    assert window_efficiency(0.1, 1.0) < 0.05
