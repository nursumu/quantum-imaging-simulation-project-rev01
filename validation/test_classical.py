"""Classical channel validation (Ch1, Ch2)."""
import numpy as np

from config import ExperimentConfig
from models import cell_phantom as cp, coherent_imaging as ch1, classical_correlation as ch2
from calculations.detector_model import noise_levels, detect
from config import NoiseConfig

CFG = ExperimentConfig()


def blank_phantom(n=256):
    ph = cp.generate(cp.preset("mixed"), n=n)
    for k in ("A", "S", "phi"):
        ph[k] = np.zeros_like(ph[k])
    ph["T"] = np.ones_like(ph["T"])
    ph["t"] = np.ones_like(ph["t"])
    return ph


def test_blank_sample_uniform_intensity():
    ph = blank_phantom()
    p = ch1.prepare(ph, CFG)
    assert np.max(np.abs(p["I_rel"] - 1)) < 1e-10


def test_analytic_intensity_limit_smooth_absorber():
    """Band-limited absorber fully inside the pupil: I = T exactly (<= 1 %)."""
    ph = blank_phantom()
    X, Y = ph["X"], ph["Y"]
    T = 1 - 0.15 * np.exp(-(X**2 + Y**2) / (2 * 4.0**2))
    ph["T"], ph["t"] = T, np.sqrt(T).astype(complex)
    p = ch1.prepare(ph, CFG)
    assert np.max(np.abs(p["I"] - T)) / T.max() < 0.01


def test_energy_accounting_closes():
    ph = cp.generate(cp.preset("mixed"))
    p = ch1.prepare(ph, CFG)
    a = ch1.acquire(p, ph, CFG, np.random.default_rng(0))["accounting"]
    total = a.sample_absorbed + a.sample_scattered + a.transmitted
    assert np.isclose(total, a.sample_incident, rtol=1e-10)
    assert np.isclose(a.lost_optics + a.lost_detector + a.detected_signal, a.transmitted, rtol=1e-10)


def test_poisson_mean_and_variance():
    rng = np.random.default_rng(1)
    lv = noise_levels(NoiseConfig(bg_ratio=0.0, dark_rate=0.0), 1.0, 10.0)
    mu = np.full(200000, 7.3)
    c = detect(mu, lv, rng)
    se = np.sqrt(7.3 / c.size)
    assert abs(c.mean() - 7.3) < 4 * se
    assert abs(c.var() / 7.3 - 1) < 0.02


def test_detector_efficiency_scaling():
    ph = cp.generate(cp.preset("absorption"))
    means = []
    for eta in (0.3, 0.9):
        cfg = CFG.with_(dose=1e7, noise_eta=eta, noise_bg_ratio=0.0)
        p = ch1.prepare(ph, cfg)
        means.append(ch1.acquire(p, ph, cfg, np.random.default_rng(2))["counts"].sum())
    assert abs(means[1] / means[0] - 3.0) < 0.01


def test_ch1_estimator_unbiased():
    ph = cp.generate(cp.preset("absorption"))
    cfg = CFG.with_(dose=1e6, noise_eta=0.7, noise_bg_ratio=1.0, noise_dark_rate=10.0)
    p = ch1.prepare(ph, cfg)
    est = np.mean([ch1.acquire(p, ph, cfg, np.random.default_rng(s))["T_hat"] for s in range(200)], 0)
    assert abs(est.mean() / p["I_rel"].mean() - 1) < 0.01


def test_readout_only_for_cameras():
    lv_spad = noise_levels(NoiseConfig(detector="spad", readout_e=3.0), 1.0, 1.0)
    lv_cam = noise_levels(NoiseConfig(detector="camera", readout_e=3.0), 1.0, 1.0)
    assert lv_spad.readout_e == 0.0 and lv_cam.readout_e == 3.0


def test_ch2_no_fluctuation_control_has_zero_covariance():
    ph = cp.generate(cp.preset("absorption"))
    cfg = CFG.with_(dose=1e6, corr_contrast=0.0, corr_frames=50)
    p1 = ch1.prepare(ph, cfg)
    p2 = ch2.prepare(ph, cfg, p1)
    r = ch2.acquire(p2, ph, cfg, np.random.default_rng(3))
    # pure shot noise: covariance consistent with 0 (mean over pixels within 4 SE)
    se = np.sqrt(np.var(r["cov"]) / r["cov"].size)
    assert abs(r["cov"].mean()) < 4 * se
    assert not r["cov_valid"]


def test_ch2_covariance_analytic_limit():
    """E[Cov(N_s, N_r)] = eta^2 n0^2 c^2 Var(s) T: covariance estimator recovers I_rel."""
    ph = cp.generate(cp.preset("absorption"))
    cfg = CFG.with_(dose=5e7, corr_contrast=1.0, corr_frames=200, noise_bg_ratio=0.0)
    p1 = ch1.prepare(ph, cfg)
    p2 = ch2.prepare(ph, cfg, p1)
    r = ch2.acquire(p2, ph, cfg, np.random.default_rng(4))
    assert abs(r["T_cov"].mean() / p1["I_rel"].mean() - 1) < 0.03


def test_ch2_ratio_estimator_and_cauchy_schwarz():
    ph = cp.generate(cp.preset("absorption"))
    cfg = CFG.with_(dose=1e8, corr_contrast=1.0, corr_frames=50, noise_bg_ratio=0.0)
    p1 = ch1.prepare(ph, cfg)
    p2 = ch2.prepare(ph, cfg, p1)
    r = ch2.acquire(p2, ph, cfg, np.random.default_rng(5))
    assert abs(r["T_ratio"].mean() / p1["I_rel"].mean() - 1) < 0.01
    Ns, Nr = r["Ns"], r["Nr"]
    g_sr = np.mean(Ns * Nr, 0) / (Ns.mean(0) * Nr.mean(0))
    g_ss = np.mean(Ns * Ns, 0) / Ns.mean(0) ** 2 - 1 / Ns.mean(0)  # shot-noise-corrected
    g_rr = np.mean(Nr * Nr, 0) / Nr.mean(0) ** 2 - 1 / Nr.mean(0)
    assert np.mean(g_sr) <= np.mean(np.sqrt(g_ss * g_rr)) * 1.01
