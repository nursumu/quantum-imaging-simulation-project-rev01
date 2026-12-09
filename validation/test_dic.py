"""DIC and quantum phase/DIC validation."""
import numpy as np

from config import ExperimentConfig
from models import cell_phantom as cp, classical_dic as ch4, quantum_phase_dic as ch5
from calculations.phase_estimation import ml_phase, analytic_conditional_probs

CFG = ExperimentConfig()


def ramp_phantom(slope_rad_per_um=0.3, T0=1.0):
    ph = cp.generate(cp.preset("phase"), n=256)
    X = ph["X"]
    # periodic-compatible linear ramp: choose slope so the ramp wraps by 2 pi k over the FOV
    k = round(slope_rad_per_um * 51.2 / (2 * np.pi))
    slope = 2 * np.pi * k / 51.2
    ph["phi"] = slope * X
    ph["T"] = np.full_like(X, T0)
    ph["A"] = 1 - ph["T"]
    ph["S"] = np.zeros_like(X)
    ph["t"] = np.sqrt(ph["T"]) * np.exp(1j * ph["phi"])
    return ph, slope


def test_dic_phase_difference_of_linear_ramp():
    ph, slope = ramp_phantom()
    f = ch4.dic_fields(ph, CFG)
    # the wrapped ramp phi is used via exp(i phi): compare the interference argument
    meas = np.angle(f["X1"])
    assert np.max(np.abs(meas - slope * CFG.shear_um)) < 1e-6


def test_dic_analytic_port_intensities():
    ph, slope = ramp_phantom(T0=0.8)
    f = ch4.dic_fields(ph, CFG)
    V, th = 0.9, np.pi / 2
    Ip = f["S1"] / 2 + V * np.real(f["X1"] * np.exp(1j * th)) / 2
    expect = 0.8 / 2 * (1 + V * np.cos(slope * CFG.shear_um + th))
    assert np.max(np.abs(Ip - expect)) / expect.max() < 0.01


def test_visibility_from_offset_scan():
    th = np.linspace(0, 2 * np.pi, 721)
    for V in (0.7, 0.9, 1.0):
        p, _ = analytic_conditional_probs(0.2, th, V, 1)
        assert abs((p.max() - p.min()) / (p.max() + p.min()) - V) < 1e-4


def test_phase_ambiguity():
    th = np.array([0.0, np.pi / 2])
    p1, _ = analytic_conditional_probs(0.3, th, 0.9, 2)
    p2, _ = analytic_conditional_probs(0.3 + np.pi, th, 0.9, 2)
    assert np.allclose(p1, p2)          # N=2: period pi
    p3, _ = analytic_conditional_probs(0.3 + np.pi, th, 0.9, 1)
    q1, _ = analytic_conditional_probs(0.3, th, 0.9, 1)
    assert not np.allclose(q1, p3)      # N=1 distinguishes dphi and dphi + pi


def _synthetic_counts(dphi, n_photon, V, A, thetas, rng, reps=4000):
    th = np.asarray(thetas)[:, None]
    c = V * np.cos(n_photon * dphi + th)
    Np = rng.poisson(A * (1 + c), (len(thetas), reps))
    Nm = rng.poisson(A * (1 - c), (len(thetas), reps))
    return Np, Nm


def test_ml_multi_offset_unbiased_classical_and_quantum():
    rng = np.random.default_rng(0)
    th = CFG.phase_offsets
    for n_ph in (1, 2):
        for d in (-0.4, -0.1, 0.0, 0.25, 0.6):
            Np, Nm = _synthetic_counts(d, n_ph, 0.9, 500.0, th, rng)
            est, _ = ml_phase(Np, Nm, th, 0.9, 0.0, 0.0, n_photon=n_ph, n_grid=361)
            assert abs(est.mean() - d) < 0.005


def test_ml_variance_reaches_cramer_rao():
    from calculations.fisher_information import analytic_classical_dic
    rng = np.random.default_rng(1)
    th, V, A, d = CFG.phase_offsets, 0.95, 200.0, 0.2
    Np, Nm = _synthetic_counts(d, 1, V, A, th, rng, reps=6000)
    est, _ = ml_phase(Np, Nm, th, V, 0.0, 0.0, n_grid=721)
    F = sum(2 * A * analytic_classical_dic(d, t, V, 1.0) for t in th)  # 2A photons/setting
    assert abs(est.var() * F - 1) < 0.1


def test_dic_end_to_end_high_dose_recovers_truth():
    ph = cp.generate(cp.preset("phase"))
    roi = cp.roi_masks(ph, 4)["cell"]
    cfg = CFG.with_(dose=1e9, noise_eta=0.9, noise_bg_ratio=0.0, noise_visibility_classical=1.0,
                    noise_visibility_quantum=1.0)
    p4 = ch4.prepare(ph, cfg)
    r4 = ch4.acquire(p4, ph, cfg, np.random.default_rng(2), roi=roi)
    ideal = np.angle(p4["fields"]["X1"])  # noise-free image-plane phase difference
    assert np.sqrt(np.nanmean((r4["dphi_hat"] - ideal)[roi] ** 2)) < 0.01
    p5 = ch5.prepare(ph, cfg, p4)
    r5 = ch5.acquire(p5, ph, cfg, np.random.default_rng(3), roi=roi)
    ideal2 = np.angle(p4["fields"]["X2"]) / 2
    assert np.sqrt(np.nanmean((r5["dphi_hat"] - ideal2)[roi] ** 2)) < 0.01


def test_quantum_outcomes_sum_to_one():
    o = ch5.outcome_probs(np.linspace(0.5, 1, 11), 0.7)
    assert np.allclose(o["two"] + o["one"] + o["zero"], 1.0)
