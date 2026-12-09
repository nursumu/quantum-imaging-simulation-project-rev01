"""Interactive concept visualisations.

Each function returns (plotly figure, label). label is either
'MODEL OUTPUT' (computed by the simulator's own functions) or
'CONCEPTUAL ILLUSTRATION' (schematic, not a simulation result).
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from calculations.photon_statistics import poisson_pmf
from calculations.optical_propagation import pupil, coherent_image, intensity_psf
from quantum.biphoton_state import BiphotonParams, psi_1d
from quantum.coincidence_detection import accidental_rate, window_efficiency
from calculations.phase_estimation import analytic_conditional_probs
from calculations import fisher_information as fi

MODEL, CONCEPT = "MODEL OUTPUT", "CONCEPTUAL ILLUSTRATION"


def _lay(fig, title, h=340):
    fig.update_layout(title=title, height=h, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def em_wave(wavelength_nm=810, amplitude=1.0, phase=0.0):
    x = np.linspace(0, 4, 800)  # µm
    lam = wavelength_nm * 1e-3
    E = amplitude * np.cos(2 * np.pi * x / lam + phase)
    B = amplitude * np.cos(2 * np.pi * x / lam + phase)
    fig = go.Figure([go.Scatter(x=x, y=E, name="E field (arb.)"),
                     go.Scatter(x=x, y=-0.6 * B, name="B field (scaled, ⟂)", line=dict(dash="dot"))])
    fig.update_xaxes(title="propagation distance z (µm)")
    fig.update_yaxes(title="field (arb.)")
    return _lay(fig, f"Plane EM wave, λ = {wavelength_nm} nm, f = {299792.458 / wavelength_nm:.1f} THz"), CONCEPT


def wave_particle(n_photons=200, seed=0):
    """Photon-by-photon build-up of a two-slit pattern (Poisson sampling of |U|²)."""
    x = np.linspace(-10, 10, 400)
    I = np.cos(np.pi * x / 2.0) ** 2 * np.sinc(x / 6) ** 2
    p = I / I.sum()
    rng = np.random.default_rng(seed)
    hits = rng.choice(x, size=n_photons, p=p)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("wave: intensity |U|²", f"particles: {n_photons} detections"))
    fig.add_trace(go.Scatter(x=x, y=I, name="|U|²"), 1, 1)
    fig.add_trace(go.Histogram(x=hits, nbinsx=80, name="counts"), 1, 2)
    return _lay(fig, "Wave–particle duality: detection events sample the wave intensity"), CONCEPT


def coherent_vs_incoherent(na=0.4, sep_um=1.2):
    n, fov = 256, 25.6
    x = (np.arange(n) - n / 2 + 0.5) * fov / n
    X, Y = np.meshgrid(x, x)
    obj = (np.hypot(X - sep_um / 2, Y) < 0.2) + (np.hypot(X + sep_um / 2, Y) < 0.2)
    t = obj.astype(complex)
    coh = np.abs(coherent_image(t, fov / n, 0.81, na)) ** 2
    psf = intensity_psf(n, fov / n, 0.81, na)
    inc = np.fft.ifft2(np.fft.fft2(obj.astype(float)) * np.fft.fft2(np.fft.ifftshift(psf))).real
    r = n // 2
    fig = go.Figure([go.Scatter(x=x, y=coh[r] / coh[r].max(), name="coherent illumination"),
                     go.Scatter(x=x, y=inc[r] / inc[r].max(), name="incoherent illumination")])
    fig.update_xaxes(title="x (µm)", range=[-4, 4])
    fig.update_yaxes(title="normalised intensity")
    return _lay(fig, f"Two point objects {sep_um} µm apart, NA {na}: coherent vs incoherent imaging"), MODEL


def diffraction(na=0.4):
    n, fov = 256, 25.6
    P = np.fft.fftshift(pupil(n, fov / n, 0.81, na))
    psf = intensity_psf(n, fov / n, 0.81, na)
    x = (np.arange(n) - n / 2 + 0.5) * fov / n
    fig = make_subplots(rows=1, cols=2, subplot_titles=("pupil P(f)", "intensity PSF |h|² (log)"))
    fig.add_trace(go.Heatmap(z=P, showscale=False), 1, 1)
    fig.add_trace(go.Heatmap(z=np.log10(psf / psf.max() + 1e-6), x=x, y=x, showscale=False), 1, 2)
    return _lay(fig, f"Diffraction by a circular pupil (NA {na})"), MODEL


def interference(V=0.9, theta=np.pi / 2, n_photon=1):
    d = np.linspace(-np.pi, np.pi, 600)
    p, m = analytic_conditional_probs(d, theta, V, n_photon)
    fig = go.Figure([go.Scatter(x=d, y=p, name="p+"), go.Scatter(x=d, y=m, name="p−")])
    fig.update_xaxes(title="phase difference δφ (rad)")
    fig.update_yaxes(title="output probability")
    lab = "N = 2 NOON (period π)" if n_photon == 2 else "classical (period 2π)"
    return _lay(fig, f"Interference fringes, {lab}, V = {V}"), MODEL


def poisson_plot(mu=5.0):
    k = np.arange(0, int(mu + 6 * np.sqrt(mu) + 6))
    fig = go.Figure(go.Bar(x=k, y=poisson_pmf(k, mu)))
    fig.update_xaxes(title="counts k")
    fig.update_yaxes(title="P(k)")
    return _lay(fig, f"Poisson distribution, μ = {mu:g}, σ = √μ = {np.sqrt(mu):.2f} (shot noise)"), MODEL


def shot_noise(seed=0):
    rng = np.random.default_rng(seed)
    mus = np.logspace(0, 5, 30)
    rel = [np.std(rng.poisson(m, 2000)) / m for m in mus]
    fig = go.Figure([go.Scatter(x=mus, y=rel, mode="markers", name="simulated"),
                     go.Scatter(x=mus, y=1 / np.sqrt(mus), name="1/√μ")])
    fig.update_xaxes(type="log", title="mean photons μ")
    fig.update_yaxes(type="log", title="relative noise σ/μ")
    return _lay(fig, "Shot noise: relative uncertainty falls as 1/√μ"), MODEL


def biphoton_joint(sigma_p=5.0, sigma_c=1.0):
    fov = 8 * sigma_p
    psi = psi_1d(200, fov, BiphotonParams(sigma_p, sigma_c))
    x = (np.arange(200) - 100 + 0.5) * fov / 200
    fig = go.Figure(go.Heatmap(z=np.abs(psi) ** 2, x=x, y=x, colorbar=dict(title="P")))
    fig.update_xaxes(title="x_i idler (µm)")
    fig.update_yaxes(title="x_s signal (µm)")
    return _lay(fig, f"Biphoton joint probability |Ψ(x_s,x_i)|² (σ_p={sigma_p}, σ_c={sigma_c} µm)", 380), MODEL


def classical_vs_quantum_correlation(c=1.0, seed=0):
    rng = np.random.default_rng(seed)
    m = (1 - c) + c * rng.exponential(1.0, 3000)
    Ns, Nr = rng.poisson(20 * m), rng.poisson(20 * m)
    pairs = rng.poisson(20, 3000)
    Qs, Qi = rng.binomial(pairs, 0.9), rng.binomial(pairs, 0.9)
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"classical common modulation (c={c})", "photon pairs (η=0.9)"))
    fig.add_trace(go.Scatter(x=Ns, y=Nr, mode="markers", marker=dict(size=3, opacity=0.4)), 1, 1)
    fig.add_trace(go.Scatter(x=Qs, y=Qi, mode="markers", marker=dict(size=3, opacity=0.4)), 1, 2)
    nf = lambda a, b: np.var(a - b) / np.mean(a + b)
    return _lay(fig, f"Noise-reduction factor Var(N1−N2)/⟨N1+N2⟩: classical {nf(Ns, Nr):.2f} "
                     f"(≥ 1 shot-noise bound), pairs {nf(Qs, Qi):.2f} (< 1 only with quantum correlation)"), MODEL


def coincidence_window_plot(R=1e5, jitter=0.3):
    w = np.linspace(0.1, 10, 200)
    acc = accidental_rate(R, R, w)
    true = 1e4 * np.array([window_efficiency(x, jitter) for x in w])
    fig = go.Figure([go.Scatter(x=w, y=true, name="true coincidences (1e4 pairs/s × η²=1)"),
                     go.Scatter(x=w, y=acc, name=f"accidentals R_s R_i Δt (R={R:.0e}/s)")])
    fig.update_xaxes(title="coincidence window Δt (ns)")
    fig.update_yaxes(type="log", title="rate (1/s)")
    return _lay(fig, f"Coincidence window trade-off (jitter {jitter} ns RMS)"), MODEL


def photon_loss_plot():
    eta = np.linspace(0, 1, 101)
    fig = go.Figure([go.Scatter(x=eta, y=eta, name="single photon: η"),
                     go.Scatter(x=eta, y=eta**2, name="both photons: η²")])
    fig.update_xaxes(title="arm efficiency η")
    fig.update_yaxes(title="detection probability")
    return _lay(fig, "Photon loss: the two-photon η² penalty"), MODEL


def dic_measurement(shear=0.4):
    x = np.linspace(-6, 6, 600)
    phi = 1.0 * np.exp(-x**2 / 8)
    dphi = np.interp(x + shear / 2, x, phi) - np.interp(x - shear / 2, x, phi)
    fig = go.Figure([go.Scatter(x=x, y=phi, name="φ(x)"), go.Scatter(x=x, y=dphi / shear, name="δφ/s (≈ ∂φ/∂x)")])
    fig.update_xaxes(title="x (µm)")
    fig.update_yaxes(title="rad, rad/µm")
    return _lay(fig, f"DIC measures the sheared phase difference (s = {shear} µm)"), MODEL


def centroid_concept(seed=0, sigma_c=1.0, psf=1.5):
    rng = np.random.default_rng(seed)
    src = rng.normal(0, 0.3, 500)
    x1 = src + rng.normal(0, psf, 500)
    x2 = src + rng.normal(0, psf, 500)
    fig = go.Figure([go.Histogram(x=x1, name="single-photon positions", opacity=0.5, nbinsx=60),
                     go.Histogram(x=(x1 + x2) / 2, name="centroid (x1+x2)/2", opacity=0.6, nbinsx=60)])
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="x (µm)")
    return _lay(fig, "Centroid of two detections is narrower by √2 for independent blur (schematic)"), CONCEPT


def fisher_plot(V=0.9, eta=0.7, Vc=0.98):
    d = np.linspace(-np.pi / 2, np.pi / 2, 400)
    fc = fi.analytic_classical_dic(d, np.pi / 2, Vc, eta)
    fq = fi.analytic_noon2_per_pair(d, np.pi / 2, V, eta) / 2
    fig = go.Figure([go.Scatter(x=d, y=fc, name=f"classical DIC per photon (V={Vc})"),
                     go.Scatter(x=d, y=fq, name=f"N=2 NOON per photon (V={V})")])
    fig.update_xaxes(title="δφ (rad), bias θ = π/2")
    fig.update_yaxes(title="Fisher information per photon (1/rad²)")
    return _lay(fig, f"Fisher information at η = {eta}"), MODEL


CONCEPTS = {
    "Wave–particle duality": wave_particle, "Electromagnetic wave": em_wave,
    "Coherent vs incoherent light": coherent_vs_incoherent, "Diffraction": diffraction,
    "Optical interference": interference, "Classical vs quantum correlation": classical_vs_quantum_correlation,
    "Biphoton joint probability (signal–idler)": biphoton_joint, "Coincidence detection": coincidence_window_plot,
    "Photon loss": photon_loss_plot, "Poisson statistics": poisson_plot, "Shot noise": shot_noise,
    "DIC phase measurement": dic_measurement, "Centroid reconstruction": centroid_concept,
    "Fisher information": fisher_plot,
}
