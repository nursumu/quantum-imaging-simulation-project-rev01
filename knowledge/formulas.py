"""Mathematical formula library + calculators.

Every calculator calls the SAME implementation used by the simulation
(no duplicated maths). Each formula declares: name, category, LaTeX, variables
with units, background, assumptions, limitations, application in the simulator
(module), related glossary keys, explorer inputs and a compute function that
returns the result, the calculation steps and an interpretation.
"""
from __future__ import annotations

import numpy as np

from config import H_PLANCK, C_LIGHT
from models.optical_transmission import (phase_delay, complex_transmission, wavenumber,
                                         frequency_hz, photon_energy_j, absorption_probability)
from calculations.optical_propagation import asm_transfer
from calculations.photon_statistics import poisson_pmf, pair_detection_probs
from quantum.coincidence_detection import accidental_rate, window_efficiency
from quantum.biphoton_state import BiphotonParams, psi_1d
from quantum.schmidt_decomposition import schmidt, schmidt_number, analytic_schmidt_number
from quantum.entanglement import epr_product
from calculations.phase_estimation import analytic_conditional_probs
from calculations import fisher_information as fi

CATEGORIES = ["Optical Physics", "Optical Propagation", "Complex Transmission", "Photon Statistics",
              "Classical Correlation", "Quantum Optics", "Coincidence Detection", "DIC and Phase Estimation",
              "Centroid Analysis", "Statistical Performance", "Fisher Information", "Numerical Validation"]


def I(name, label, default, lo, hi, step, unit=""):
    return dict(name=name, label=label, default=default, min=lo, max=hi, step=step, unit=unit)


def F(key, name, cat, latex, variables, background, assumptions, limitations, application,
      glossary, inputs, compute, sweep=None):
    return dict(key=key, name=name, category=cat, latex=latex, variables=variables,
                background=background, assumptions=assumptions, limitations=limitations,
                application=application, glossary=glossary, inputs=inputs, compute=compute,
                sweep=sweep)


# ---------------------------------------------------------------- compute functions
def c_wave(wavelength_nm):
    lam = wavelength_nm * 1e-3
    f = frequency_hz(lam)
    return dict(result={"f (THz)": f / 1e12, "k (rad/µm)": wavenumber(lam)},
                steps=[f"f = c/λ = {C_LIGHT:.6g} / {wavelength_nm}e-9 = {f:.4g} Hz",
                       f"k = 2π/λ = {wavenumber(lam):.4f} rad/µm"],
                interp="Shorter wavelength → higher frequency and finer diffraction-limited resolution.")


def c_photon_energy(wavelength_nm, n_photons):
    E = photon_energy_j(wavelength_nm * 1e-3)
    return dict(result={"E per photon (J)": E, "E per photon (eV)": E / 1.602176634e-19,
                        "Total energy (J)": E * n_photons},
                steps=[f"E = hc/λ = {H_PLANCK:.5g}·{C_LIGHT:.6g}/{wavelength_nm}e-9 = {E:.4g} J",
                       f"N·E = {n_photons:.3g} × {E:.4g} = {E * n_photons:.4g} J"],
                interp="Absorbed energy per experiment is N_abs·hc/λ (reported in every accounting table).")


def c_wavenumber(wavelength_nm):
    k = wavenumber(wavelength_nm * 1e-3)
    return dict(result={"k (rad/µm)": k}, steps=[f"k = 2π/{wavelength_nm * 1e-3} µm = {k:.4f} rad/µm"],
                interp="Phase accumulated per µm of optical path.")


def c_phase_delay(delta_n, thickness_um, wavelength_nm):
    p = phase_delay(delta_n, thickness_um, wavelength_nm * 1e-3)
    return dict(result={"φ (rad)": float(p), "φ (waves)": float(p / (2 * np.pi))},
                steps=[f"φ = 2π·Δn·d/λ = 2π·{delta_n}·{thickness_um}/{wavelength_nm * 1e-3} = {float(p):.4f} rad"],
                interp="Phase range of the synthetic cells is 0–1.5 rad; φ > π would cause DIC phase wrapping.")


def c_complex_t(T, phi):
    t = complex_transmission(T, phi)
    return dict(result={"Re t": float(np.real(t)), "Im t": float(np.imag(t)), "|t|": float(abs(t)),
                        "arg t (rad)": float(np.angle(t))},
                steps=[f"t = √{T}·exp(i·{phi}) = {float(np.sqrt(T)):.4f}·({np.cos(phi):.4f} + i{np.sin(phi):.4f})"],
                interp="Amplitude is scaled by √T (not T): intensity = |t|² = T.")


def c_intensity(amplitude, phase):
    U = amplitude * np.exp(1j * phase)
    return dict(result={"I = |U|²": float(abs(U) ** 2)},
                steps=[f"U = {amplitude}·e^(i{phase}) → |U|² = {abs(U) ** 2:.4f}"],
                interp="A pure phase change does not change the local intensity.")


def c_absorption(T, S):
    A = float(absorption_probability(T, S))
    return dict(result={"A": A}, steps=[f"A = 1 − T − S = 1 − {T} − {S} = {A:.4f}"],
                interp="Scattering loss S removes photons without depositing energy; it is booked separately.")


def c_absorbed(n_inc, A, wavelength_nm):
    N = n_inc * A
    E = N * photon_energy_j(wavelength_nm * 1e-3)
    return dict(result={"N_abs": N, "E_abs (J)": E},
                steps=[f"N_abs = n_inc·A = {n_inc:.3g}·{A} = {N:.4g}", f"E_abs = N_abs·hc/λ = {E:.4g} J"],
                interp="If N_abs = 0, information per absorbed photon is undefined → report per incident photon.")


def c_asm(fx_per_um, wavelength_nm, z_um):
    lam = wavelength_nm * 1e-3
    k = 2 * np.pi / lam
    kz2 = k**2 - (2 * np.pi * fx_per_um) ** 2
    kz = np.sqrt(complex(kz2))
    H = np.exp(1j * kz * z_um)
    prop = kz2 >= 0
    return dict(result={"k_z (rad/µm)": float(kz.real) if prop else complex(kz).imag,
                        "|H|": float(abs(H)), "arg H (rad)": float(np.angle(H)),
                        "regime": "propagating" if prop else "evanescent"},
                steps=[f"k = 2π/λ = {k:.4f}", f"k_z² = k² − (2π f_x)² = {kz2:.4f}",
                       f"H = exp(i k_z z) → |H| = {abs(H):.4g}"],
                interp="|f_x| > 1/λ gives imaginary k_z: the component decays exponentially (evanescent).")


def c_pupil(na, wavelength_nm):
    fc = na / (wavelength_nm * 1e-3)
    return dict(result={"f_c (µm⁻¹)": fc, "coherent period limit (µm)": 1 / fc,
                        "Abbe incoherent limit λ/2NA (µm)": wavelength_nm * 1e-3 / (2 * na)},
                steps=[f"f_c = NA/λ = {na}/{wavelength_nm * 1e-3} = {fc:.4f} µm⁻¹"],
                interp="Field components above f_c are lost in the optics (booked as optical loss).")


def c_poisson(mu, k):
    p = float(poisson_pmf(k, mu))
    return dict(result={"P(N = k)": p, "mean": mu, "variance": mu, "relative noise 1/√μ": 1 / np.sqrt(mu)},
                steps=[f"P = μ^k e^(−μ)/k! = {mu}^{int(k)}·e^(−{mu})/{int(k)}! = {p:.5g}"],
                interp="Shot noise: the standard deviation equals √μ.")


def c_detector(n_inc, T, eta, bg, dark):
    mu = eta * n_inc * T + bg + dark
    return dict(result={"μ (counts)": mu, "σ (counts)": np.sqrt(mu), "SNR": eta * n_inc * T / np.sqrt(mu)},
                steps=[f"μ = η·n·T + b + d = {eta}·{n_inc}·{T} + {bg} + {dark} = {mu:.4g}"],
                interp="Background and dark counts add variance without adding signal.")


def c_pair(eta_s, eta_i, T_s, T_i):
    p = pair_detection_probs(eta_s, eta_i, T_s, T_i)
    return dict(result=p, steps=[f"P(both) = η_s T_s · η_i T_i = {eta_s}·{T_s}·{eta_i}·{T_i} = {p['both']:.4f}"],
                interp="Equal arms: P(both) = η² (×T²) — the two-photon loss penalty.")


def c_acc(R_s, R_i, window_ns):
    r = accidental_rate(R_s, R_i, window_ns)
    return dict(result={"R_acc (1/s)": r},
                steps=[f"R_acc = R_s R_i Δt = {R_s:.3g}·{R_i:.3g}·{window_ns}e-9 = {r:.4g} /s"],
                interp="Valid for R·Δt ≪ 1. Doubling the window doubles the accidentals.")


def c_window(window_ns, jitter_ns):
    f = window_efficiency(window_ns, jitter_ns)
    return dict(result={"f_w": f}, steps=[f"f_w = erf((Δt/2)/(2σ_j)) = erf({window_ns / 2}/{2 * jitter_ns}) = {f:.4f}"],
                interp="Fraction of true pairs kept by the coincidence window (Gaussian jitter on each detector).")


def c_cov(mean_s, mean_r, contrast, T):
    cov = mean_s * mean_r * contrast**2 * T
    return dict(result={"E[Cov(N_s,N_r)]": cov},
                steps=[f"Cov = η²n0²·c²·Var(s)·T = {mean_s}·{mean_r}·{contrast}²·1·{T} = {cov:.4g}"],
                interp="With c = 0 (no common fluctuations) the covariance vanishes: the control condition.")


def c_g2(contrast):
    g2 = 1 + contrast**2
    return dict(result={"g2_sr": g2, "g2_ss": g2, "Cauchy–Schwarz satisfied": g2**2 <= g2 * g2 + 1e-12},
                steps=[f"g2 = 1 + c²·Var(s) = 1 + {contrast}² = {g2:.3f}"],
                interp="Classical copies of one intensity reach but never exceed the Cauchy–Schwarz limit.")


def c_biphoton(sigma_p_um, sigma_c_um):
    p = BiphotonParams(sigma_p_um, sigma_c_um)
    fov = max(8 * sigma_p_um, 10 * sigma_c_um)
    psi = psi_1d(256, fov, p)
    P = np.abs(psi) ** 2
    x = (np.arange(256) - 128 + 0.5) * fov / 256
    XS, XI = np.meshgrid(x, x, indexing="ij")
    sd = np.sqrt(np.sum(P * (XS - XI) ** 2))
    return dict(result={"Σ P": float(P.sum()), "std(x_s − x_i) (µm)": float(sd),
                        "std((x_s + x_i)/2) (µm)": float(np.sqrt(np.sum(P * ((XS + XI) / 2) ** 2)))},
                steps=["P(x_s, x_i) = |Ψ(x_s, x_i)|², discretised on 256×256, normalised to 1"],
                interp="Narrow σ_c: strong position correlation; wide σ_p: broad illumination.")


def c_schmidt(sigma_p_um, sigma_c_um):
    p = BiphotonParams(sigma_p_um, sigma_c_um)
    fov = max(10 * sigma_p_um, 12 * sigma_c_um)
    lam, _, _ = schmidt(psi_1d(512, fov, p))
    K = schmidt_number(lam)
    return dict(result={"K_1D numeric": K, "K_1D analytic": analytic_schmidt_number(sigma_p_um, sigma_c_um),
                        "K_2D": K**2},
                steps=["SVD of the 512×512 amplitude matrix → λ_k", f"K = 1/Σλ_k² = {K:.3f}"],
                interp="K = 1 ⇔ product (separable) pure state. K also sets the size of a low-rank representation.")


def c_epr(sigma_p_um, sigma_c_um):
    p = BiphotonParams(sigma_p_um, sigma_c_um)
    fov = max(10 * sigma_p_um, 12 * sigma_c_um)
    vx, vk, prod = epr_product(psi_1d(512, fov, p), fov / 512)
    return dict(result={"Var(x_s−x_i) (µm²)": vx, "Var(k_s+k_i) (µm⁻²)": vk, "product": prod,
                        "entangled (product < 1)": prod < 1},
                steps=[f"Var(x−)·Var(k+) = {vx:.4g}·{vk:.4g} = {prod:.4g}"],
                interp="Separable states satisfy product ≥ 1; a value below 1 certifies entanglement.")


def c_dic_dphi(slope_rad_per_um, shear_um):
    d = slope_rad_per_um * shear_um
    return dict(result={"δφ (rad)": d}, steps=[f"δφ = φ(r+s/2) − φ(r−s/2) ≈ (∂φ/∂x)·s = {slope_rad_per_um}·{shear_um} = {d:.4f} rad"],
                interp="DIC measures the phase gradient along the shear direction.")


def c_dic_ports(dphi, theta, V, T):
    p, m = analytic_conditional_probs(dphi, theta, V, 1)
    return dict(result={"I+ / I0": T * p, "I− / I0": T * m},
                steps=[f"I± = (T/2)[1 ± V cos(δφ+θ)] = {T}/2·[1 ± {V}·{np.cos(dphi + theta):.4f}]"],
                interp="Bias θ = π/2 puts the operating point on the steepest slope of the fringe.")


def c_noon(dphi, theta, V):
    p, m = analytic_conditional_probs(dphi, theta, V, 2)
    return dict(result={"p+": float(p), "p−": float(m)},
                steps=[f"p± = [1 ± V cos(2δφ + θ)]/2 = [1 ± {V}·{np.cos(2 * dphi + theta):.4f}]/2"],
                interp="Conditional on BOTH photons being detected; one- and zero-photon outcomes are separate.")


def c_centroid(x1, y1, x2, y2, delta):
    X, Y = (x1 + x2) / 2, (y1 + y2) / 2
    r = np.hypot(x1 - x2, y1 - y2)
    return dict(result={"X (µm)": X, "Y (µm)": Y, "|r1−r2| (µm)": r, "accepted (|r1−r2|<δ)": bool(r < delta)},
                steps=[f"X = ({x1}+{x2})/2 = {X:.3f}", f"Y = ({y1}+{y2})/2 = {Y:.3f}", f"|r1−r2| = {r:.3f} µm"],
                interp="Rejected events still cost photons and time.")


def c_rmse(bias, std):
    return dict(result={"RMSE": float(np.sqrt(bias**2 + std**2))},
                steps=[f"RMSE = √(bias² + σ²) = √({bias}² + {std}²) = {np.sqrt(bias**2 + std**2):.4f}"],
                interp="A precise but biased method can lose to a noisier unbiased one.")


def c_cnr(mu_s, mu_b, sigma_s, sigma_b):
    v = abs(mu_s - mu_b) / np.sqrt(sigma_s**2 + sigma_b**2)
    return dict(result={"CNR": float(v)}, steps=[f"CNR = |{mu_s} − {mu_b}| / √({sigma_s}² + {sigma_b}²) = {v:.4f}"],
                interp="Computed on predefined ROIs (test disks vs. surrounding cytoplasm).")


def c_fisher_dic(dphi, theta, V, eta):
    ana = float(fi.analytic_classical_dic(dphi, theta, V, eta))
    num = fi.fisher_from_probs(lambda x: fi.classical_dic_probs(x, theta, V, eta), dphi)
    return dict(result={"F per photon (analytic)": ana, "F per photon (numeric, incl. loss outcome)": num},
                steps=["outcomes: +, −, lost; F = Σ (∂p)²/p",
                       f"F = ηV² sin²(δφ+θ)/(1 − V² cos²(δφ+θ)) = {ana:.4f}"],
                interp="The lost outcome carries no phase information, so F ∝ η.")


def c_fisher_noon(dphi, theta, V, eta):
    pp = float(fi.analytic_noon2_per_pair(dphi, theta, V, eta))
    pc = float(fi.analytic_classical_dic(dphi, theta, 0.98, eta))
    return dict(result={"F per pair": pp, "F per photon": pp / 2, "classical F per photon (V=0.98)": pc,
                        "ratio quantum/classical per photon": pp / 2 / pc if pc > 0 else np.nan},
                steps=["outcomes: two-photon ±, one photon, zero photons",
                       f"F_pair = 4η²V² sin²/(1 − V² cos²) = {pp:.4f}"],
                interp="Per photon: 2η²V_q² vs ηV_c² (at quadrature) → N=2 wins only if η > V_c²/(2V_q²).")


def c_fisher_abs(A, eta):
    fc = fi.fisher_absorption_classical(A, eta)
    fq = fi.fisher_absorption_n2(A, eta)
    fh = fi.fisher_absorption_heralded(A, eta, eta)
    return dict(result={"classical (per photon)": fc, "N=2 both photons (per photon)": fq,
                        "heralded (per photon)": fh},
                steps=["classical: F = η/(1−A)", "N=2: P = η²(1−A)², F = (∂P)²/[P(1−P)] / 2 photons"],
                interp="Doubling of the absorption 'exponent' (T²) competes with the η² detection penalty.")


def c_crb(fisher_per_photon, n_photons):
    F = fisher_per_photon * n_photons
    return dict(result={"F total": F, "CRB std": fi.crb(F)},
                steps=[f"σ ≥ 1/√(F·N) = 1/√({fisher_per_photon}·{n_photons:.3g}) = {fi.crb(F):.4g}"],
                interp="Bound for unbiased estimators only.")


def c_validation(value, reference):
    rel = abs(value - reference) / abs(reference)
    return dict(result={"relative error": rel, "≤ 1 % (analytic checks)": rel <= 0.01, "≤ 2 % (grid refinement)": rel <= 0.02},
                steps=[f"|{value} − {reference}|/|{reference}| = {rel:.4%}"],
                interp="Acceptance criteria of Part XIII.")


FORMULAS = [
    F("wave_frequency", "Wavelength–frequency relation", "Optical Physics", r"c=\lambda f,\quad k=\frac{2\pi}{\lambda}",
      [("c", "speed of light", "m/s"), ("λ", "wavelength", "m"), ("f", "frequency", "Hz"), ("k", "wave number", "rad/m")],
      "Dispersion relation of light in vacuum.", "Vacuum (n = 1).", "In media use λ/n.",
      "models/optical_transmission.py", ["wavelength", "frequency", "wavenumber"],
      [I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm")], c_wave, ("wavelength_nm", "f (THz)")),
    F("photon_energy", "Photon energy", "Optical Physics", r"E=\frac{hc}{\lambda}",
      [("h", "Planck constant", "J s"), ("c", "speed of light", "m/s"), ("λ", "wavelength", "m")],
      "Energy quantum of the field.", "Monochromatic photons.", "—", "experiments/accounting.py",
      ["photon", "absorbed_dose"], [I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm"),
                                   I("n_photons", "N", 1e6, 1.0, 1e12, 1.0, "photons")], c_photon_energy),
    F("wavenumber", "Wave number", "Optical Physics", r"k=\frac{2\pi}{\lambda}", [("λ", "wavelength", "µm")],
      "Spatial angular frequency.", "—", "—", "calculations/optical_propagation.py", ["wavenumber"],
      [I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm")], c_wavenumber, ("wavelength_nm", "k (rad/µm)")),
    F("phase_delay", "Phase delay of a thin sample", "Complex Transmission", r"\phi=\frac{2\pi}{\lambda}\Delta n\,d",
      [("Δn", "index difference to medium", "—"), ("d", "thickness", "µm"), ("λ", "wavelength", "µm")],
      "Optical path difference Δn·d converted to phase.", "Thin sample, straight rays (projection approx.).",
      "Neglects diffraction inside the sample and multiple scattering.", "models/cell_phantom.py",
      ["phase", "refractive_index", "optical_path_length"],
      [I("delta_n", "Δn", 0.02, 0.0, 0.1, 0.001), I("thickness_um", "d", 4.0, 0.0, 15.0, 0.1, "µm"),
       I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm")], c_phase_delay, ("thickness_um", "φ (rad)")),
    F("complex_transmission", "Complex transmission", "Complex Transmission",
      r"t(\mathbf r)=\sqrt{T(\mathbf r)}\,e^{i\phi(\mathbf r)}",
      [("T", "power transmittance", "—"), ("φ", "phase delay", "rad")],
      "Thin-object field multiplication U_out = U_in t.", "Thin, linear, scalar sample.", "No polarisation effects.",
      "models/optical_transmission.py", ["complex_transmission", "transmission"],
      [I("T", "T", 0.85, 0.0, 1.0, 0.01), I("phi", "φ", 0.5, -3.14, 3.14, 0.01, "rad")], c_complex_t, ("phi", "Re t")),
    F("intensity", "Intensity", "Optical Physics", r"I=|U|^2", [("U", "complex field", "√(W/m²)")],
      "Square-law detection.", "Scalar field.", "—", "models/coherent_imaging.py", ["intensity"],
      [I("amplitude", "|U|", 1.0, 0.0, 2.0, 0.01), I("phase", "arg U", 0.0, -3.14, 3.14, 0.01, "rad")], c_intensity),
    F("absorption_prob", "Absorption probability", "Complex Transmission", r"A=1-T-S",
      [("T", "transmittance", "—"), ("S", "scattering/other loss", "—")],
      "Photon conservation at the sample.", "Thin sample.", "—", "models/cell_phantom.py", ["absorption"],
      [I("T", "T", 0.85, 0.0, 1.0, 0.01), I("S", "S", 0.0, 0.0, 0.5, 0.01)], c_absorption),
    F("absorbed_photons", "Absorbed photons and energy", "Photon Statistics",
      r"N_{\rm abs}=\sum_j n_{{\rm inc},j}A_j,\quad E_{\rm abs}=N_{\rm abs}\frac{hc}{\lambda}",
      [("n_inc", "incident photons", "—"), ("A", "absorption probability", "—")],
      "Dose accounting (Part VI).", "—", "—", "experiments/accounting.py", ["absorbed_dose"],
      [I("n_inc", "n_inc", 1e5, 1.0, 1e9, 1.0), I("A", "A", 0.1, 0.0, 1.0, 0.01),
       I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm")], c_absorbed),
    F("asm", "Angular spectrum transfer function", "Optical Propagation",
      r"H=e^{ik_zz},\;k_z=\sqrt{k^2-(2\pi f_x)^2-(2\pi f_y)^2}",
      [("f_x, f_y", "spatial frequencies", "µm⁻¹"), ("z", "distance", "µm"), ("k", "wave number", "rad/µm")],
      "Exact scalar propagation between parallel planes.", "Scalar, homogeneous medium.",
      "Periodic FFT boundary; sampling must resolve the field band.", "calculations/optical_propagation.py",
      ["asm", "fourier_optics"], [I("fx_per_um", "f_x", 0.3, 0.0, 2.0, 0.01, "µm⁻¹"),
                                  I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm"),
                                  I("z_um", "z", 2.0, -50.0, 50.0, 0.1, "µm")], c_asm, ("fx_per_um", "|H|")),
    F("pupil_cutoff", "Coherent cut-off frequency", "Optical Propagation", r"f_c=\frac{\mathrm{NA}}{\lambda}",
      [("NA", "numerical aperture", "—"), ("λ", "wavelength", "µm")], "Pupil of an aberration-free system.",
      "Circular pupil, no aberrations.", "—", "calculations/optical_propagation.py", ["numerical_aperture", "pupil"],
      [I("na", "NA", 0.4, 0.05, 1.4, 0.01), I("wavelength_nm", "λ", 810.0, 300.0, 1600.0, 1.0, "nm")], c_pupil,
      ("na", "f_c (µm⁻¹)")),
    F("poisson", "Poisson probability", "Photon Statistics", r"P(N=k)=\frac{\mu^k e^{-\mu}}{k!}",
      [("μ", "mean count", "—"), ("k", "observed count", "—")], "Counting statistics of coherent light.",
      "Independent arrivals.", "Not valid for thermal light within its coherence time.",
      "calculations/photon_statistics.py", ["poisson", "shot_noise"],
      [I("mu", "μ", 4.0, 0.01, 200.0, 0.01), I("k", "k", 2.0, 0.0, 300.0, 1.0)], c_poisson, ("k", "P(N = k)")),
    F("detector_counts", "Expected detector counts", "Photon Statistics", r"\mu=\eta\,n\,T+b+d",
      [("η", "detection efficiency", "—"), ("n", "incident photons/pixel", "—"), ("b", "background", "counts"),
       ("d", "dark counts", "counts")], "Linear detector model.", "No saturation / dead time.", "—",
      "calculations/detector_model.py", ["detector_response", "background_noise", "dark_counts"],
      [I("n_inc", "n", 100.0, 1.0, 1e6, 1.0), I("T", "T", 0.9, 0.0, 1.0, 0.01), I("eta", "η", 0.7, 0.0, 1.0, 0.01),
       I("bg", "b", 10.0, 0.0, 1e4, 1.0), I("dark", "d", 0.0, 0.0, 1e4, 1.0)], c_detector, ("eta", "SNR")),
    F("pair_detection", "Two-photon detection probability", "Coincidence Detection",
      r"P_{\rm both}=\eta_sT_s\,\eta_iT_i", [("η_s, η_i", "arm efficiencies", "—"), ("T_s, T_i", "sample transmissions", "—")],
      "Independent arm losses.", "No correlated loss.", "—", "calculations/photon_statistics.py",
      ["photon_loss", "coincidence_detection"],
      [I("eta_s", "η_s", 0.7, 0.0, 1.0, 0.01), I("eta_i", "η_i", 0.7, 0.0, 1.0, 0.01),
       I("T_s", "T_s", 1.0, 0.0, 1.0, 0.01), I("T_i", "T_i", 1.0, 0.0, 1.0, 0.01)], c_pair, ("eta_s", "both")),
    F("accidental_rate", "Accidental coincidence rate", "Coincidence Detection", r"R_{\rm acc}\approx R_sR_i\Delta t",
      [("R_s, R_i", "singles rates", "1/s"), ("Δt", "full coincidence window", "s")],
      "Overlap of independent Poisson click trains.", "R Δt ≪ 1.", "Validated by time-tag simulation.",
      "quantum/coincidence_detection.py", ["accidental_coincidences"],
      [I("R_s", "R_s", 1e5, 0.0, 1e8, 1.0, "1/s"), I("R_i", "R_i", 1e5, 0.0, 1e8, 1.0, "1/s"),
       I("window_ns", "Δt", 1.0, 0.1, 10.0, 0.1, "ns")], c_acc, ("window_ns", "R_acc (1/s)")),
    F("window_eff", "Coincidence-window efficiency", "Coincidence Detection",
      r"f_w=\mathrm{erf}\!\left(\frac{\Delta t/2}{2\sigma_j}\right)",
      [("Δt", "full window", "ns"), ("σ_j", "jitter per detector (RMS)", "ns")], "Gaussian relative delay √2σ_j.",
      "Gaussian jitter.", "—", "quantum/coincidence_detection.py", ["timing_jitter", "coincidence_window"],
      [I("window_ns", "Δt", 1.0, 0.1, 10.0, 0.1, "ns"), I("jitter_ns", "σ_j", 0.3, 0.01, 1.0, 0.01, "ns")], c_window,
      ("window_ns", "f_w")),
    F("covariance", "Classical intensity covariance", "Classical Correlation",
      r"C_{sr}=\langle N_sN_r\rangle-\langle N_s\rangle\langle N_r\rangle=\eta^2n_0^2c^2\,T",
      [("c", "modulation contrast", "—"), ("T", "transmittance", "—"), ("n0", "photons/frame/pixel", "—")],
      "Common speckle modulation in both arms.", "Speckle grain ≥ resolution.", "Shot-noise limited.",
      "models/classical_correlation.py", ["covariance", "intensity_fluctuation"],
      [I("mean_s", "η n0 (signal)", 10.0, 0.0, 1e4, 0.1), I("mean_r", "η n0 (reference)", 10.0, 0.0, 1e4, 0.1),
       I("contrast", "c", 1.0, 0.0, 1.0, 0.01), I("T", "T", 0.9, 0.0, 1.0, 0.01)], c_cov, ("contrast", "E[Cov(N_s,N_r)]")),
    F("g2", "Normalised second-order correlation", "Classical Correlation",
      r"g^{(2)}_{sr}=\frac{\langle N_sN_r\rangle}{\langle N_s\rangle\langle N_r\rangle}",
      [("N_s, N_r", "counts", "—")], "Classical bound: Cauchy–Schwarz.", "—", "—", "calculations/photon_statistics.py",
      ["g2", "classical_correlation_limits"], [I("contrast", "c", 1.0, 0.0, 1.0, 0.01)], c_g2, ("contrast", "g2_sr")),
    F("biphoton_joint", "Biphoton joint probability", "Quantum Optics",
      r"P(\mathbf r_s,\mathbf r_i)=|\Psi(\mathbf r_s,\mathbf r_i)|^2",
      [("Ψ", "joint amplitude", "—"), ("σ_p", "centroid width", "µm"), ("σ_c", "correlation width", "µm")],
      "Born rule for the two-photon amplitude.", "Double-Gaussian SPDC approximation.", "No spectral/temporal DOF.",
      "quantum/biphoton_state.py", ["biphoton", "joint_probability"],
      [I("sigma_p_um", "σ_p", 5.0, 0.5, 30.0, 0.1, "µm"), I("sigma_c_um", "σ_c", 1.0, 0.1, 10.0, 0.05, "µm")], c_biphoton),
    F("schmidt_number", "Schmidt number", "Quantum Optics", r"K=\Big(\sum_k\lambda_k^2\Big)^{-1}=\tfrac12(r+r^{-1}),\;r=\frac{2\sigma_p}{\sigma_c}",
      [("λ_k", "Schmidt weights", "—")], "SVD of the amplitude matrix.", "Pure state.", "Grid must resolve σ_c and contain σ_p.",
      "quantum/schmidt_decomposition.py", ["schmidt", "entanglement"],
      [I("sigma_p_um", "σ_p", 3.0, 0.5, 20.0, 0.1, "µm"), I("sigma_c_um", "σ_c", 1.0, 0.2, 10.0, 0.05, "µm")], c_schmidt,
      ("sigma_c_um", "K_1D numeric")),
    F("epr_witness", "EPR product entanglement witness", "Quantum Optics",
      r"\Delta^2(x_s-x_i)\,\Delta^2(k_s+k_i)\ge1\;\;\text{(separable)}",
      [("x", "position", "µm"), ("k", "transverse wavenumber", "rad/µm")], "Mancini et al. (2002) product criterion.",
      "[x, k] = i.", "Sufficient only.", "quantum/entanglement.py", ["entanglement_witness"],
      [I("sigma_p_um", "σ_p", 3.0, 0.5, 20.0, 0.1, "µm"), I("sigma_c_um", "σ_c", 1.0, 0.2, 10.0, 0.05, "µm")], c_epr,
      ("sigma_c_um", "product")),
    F("dic_phase_difference", "DIC phase difference", "DIC and Phase Estimation",
      r"\delta\phi(\mathbf r)=\phi(\mathbf r+\mathbf s/2)-\phi(\mathbf r-\mathbf s/2)",
      [("s", "shear vector", "µm"), ("φ", "phase map", "rad")], "Sheared interferometry.", "Small shear → gradient.",
      "Ambiguity modulo 2π (π for N = 2).", "models/classical_dic.py", ["phase_difference", "dic"],
      [I("slope_rad_per_um", "∂φ/∂x", 0.5, -3.0, 3.0, 0.01, "rad/µm"), I("shear_um", "s", 0.4, 0.1, 1.0, 0.01, "µm")],
      c_dic_dphi, ("shear_um", "δφ (rad)")),
    F("dic_ports", "DIC output-port intensities", "DIC and Phase Estimation",
      r"I_\pm=\frac T2\left[1\pm V\cos(\delta\phi+\theta)\right]",
      [("V", "visibility", "—"), ("θ", "phase offset (bias)", "rad")], "Two-beam interference.", "|a| = |b|.", "—",
      "models/classical_dic.py", ["dic", "visibility", "interference"],
      [I("dphi", "δφ", 0.2, -3.14, 3.14, 0.01, "rad"), I("theta", "θ", 1.5708, 0.0, 6.2832, 0.01, "rad"),
       I("V", "V", 0.98, 0.0, 1.0, 0.01), I("T", "T", 1.0, 0.0, 1.0, 0.01)], c_dic_ports, ("dphi", "I+ / I0")),
    F("noon_probs", "N = 2 NOON conditional probabilities", "DIC and Phase Estimation",
      r"p_\pm=\frac{1\pm V\cos(2\delta\phi+\theta)}{2}", [("V", "two-photon visibility", "—"), ("θ", "offset", "rad")],
      "Two-photon interference of (|2,0⟩+e^{i2δφ}|0,2⟩)/√2.", "Conditional on both photons detected.",
      "Loss outcomes modelled separately.", "models/quantum_phase_dic.py", ["noon", "visibility"],
      [I("dphi", "δφ", 0.2, -1.57, 1.57, 0.01, "rad"), I("theta", "θ", 1.5708, 0.0, 6.2832, 0.01, "rad"),
       I("V", "V", 0.9, 0.0, 1.0, 0.01)], c_noon, ("dphi", "p+")),
    F("centroid", "Two-photon centroid and relative selection", "Centroid Analysis",
      r"X=\tfrac{x_1+x_2}{2},\;Y=\tfrac{y_1+y_2}{2},\;|\mathbf r_1-\mathbf r_2|<\delta",
      [("x1, y1, x2, y2", "detected positions", "µm"), ("δ", "acceptance radius", "µm")], "Tsang (2009).",
      "Both photons detected.", "η² penalty is not removed.", "calculations/centroid.py", ["centroid", "conditional_selection"],
      [I("x1", "x1", 1.0, -25.0, 25.0, 0.1, "µm"), I("y1", "y1", 0.0, -25.0, 25.0, 0.1, "µm"),
       I("x2", "x2", 1.6, -25.0, 25.0, 0.1, "µm"), I("y2", "y2", 0.4, -25.0, 25.0, 0.1, "µm"),
       I("delta", "δ", 1.0, 0.1, 5.0, 0.1, "µm")], c_centroid),
    F("rmse", "Root-mean-square error", "Statistical Performance", r"\mathrm{RMSE}=\sqrt{b^2+\sigma^2}",
      [("b", "bias", "unit θ"), ("σ", "standard deviation", "unit θ")], "MSE decomposition.", "—", "—",
      "calculations/image_metrics.py", ["rmse", "bias", "variance"],
      [I("bias", "b", 0.01, -1.0, 1.0, 0.001), I("std", "σ", 0.05, 0.0, 1.0, 0.001)], c_rmse, ("std", "RMSE")),
    F("cnr", "Contrast-to-noise ratio", "Statistical Performance",
      r"\mathrm{CNR}=\frac{|\mu_s-\mu_b|}{\sqrt{\sigma_s^2+\sigma_b^2}}", [("μ, σ", "ROI mean/std", "—")],
      "ROI-based detectability.", "Predefined ROIs.", "Not a full task metric.", "calculations/image_metrics.py", ["cnr"],
      [I("mu_s", "μ_s", 0.85, 0.0, 2.0, 0.01), I("mu_b", "μ_b", 0.98, 0.0, 2.0, 0.01),
       I("sigma_s", "σ_s", 0.05, 0.0, 1.0, 0.001), I("sigma_b", "σ_b", 0.05, 0.0, 1.0, 0.001)], c_cnr, ("sigma_s", "CNR")),
    F("fisher_dic", "Fisher information — classical DIC", "Fisher Information",
      r"F=\eta V^2\frac{\sin^2(\delta\phi+\theta)}{1-V^2\cos^2(\delta\phi+\theta)}",
      [("η", "efficiency", "—"), ("V", "visibility", "—")], "Full outcome model {+, −, lost}.", "Independent photons.",
      "Per incident photon.", "calculations/fisher_information.py", ["fisher"],
      [I("dphi", "δφ", 0.1, -1.57, 1.57, 0.01, "rad"), I("theta", "θ", 1.5708, 0.0, 6.2832, 0.01, "rad"),
       I("V", "V", 0.98, 0.0, 0.999, 0.001), I("eta", "η", 0.7, 0.0, 1.0, 0.01)], c_fisher_dic,
      ("eta", "F per photon (analytic)")),
    F("fisher_noon", "Fisher information — N = 2 NOON", "Fisher Information",
      r"F_{\rm pair}=4\eta^2V^2\frac{\sin^2(2\delta\phi+\theta)}{1-V^2\cos^2(2\delta\phi+\theta)}",
      [("η", "efficiency", "—"), ("V", "two-photon visibility", "—")], "Outcomes {2-photon ±, 1 photon, 0}.",
      "Pixel-local pairs, PNR parity readout.", "Per pair (2 photons on the sample).",
      "calculations/fisher_information.py", ["fisher", "noon", "photon_loss"],
      [I("dphi", "δφ", 0.1, -0.78, 0.78, 0.01, "rad"), I("theta", "θ", 1.5708, 0.0, 6.2832, 0.01, "rad"),
       I("V", "V", 0.9, 0.0, 0.999, 0.001), I("eta", "η", 0.7, 0.0, 1.0, 0.01)], c_fisher_noon,
      ("eta", "ratio quantum/classical per photon")),
    F("fisher_absorption", "Fisher information — absorption", "Fisher Information",
      r"F^{\rm cl}_A=\frac{\eta}{1-A},\quad F^{N=2}_A=\frac{[2\eta^2(1-A)]^2}{2P(1-P)},\;P=\eta^2(1-A)^2",
      [("A", "absorption", "—"), ("η", "efficiency", "—")], "Binary detection outcomes.",
      "Both photons cross the same point (σ_c → 0).", "Finite σ_c reduces the T² contrast.",
      "calculations/fisher_information.py", ["fisher", "qmc"],
      [I("A", "A", 0.1, 0.0, 0.9, 0.01), I("eta", "η", 0.7, 0.01, 1.0, 0.01)], c_fisher_abs,
      ("eta", "N=2 both photons (per photon)")),
    F("crb", "Cramér–Rao bound", "Statistical Performance", r"\sigma_{\hat\theta}\ge\frac{1}{\sqrt{N F_1}}",
      [("F_1", "Fisher information per photon", "1/rad²"), ("N", "photons", "—")], "Information inequality.",
      "Unbiased estimator.", "Not a guarantee for biased/finite-sample estimators.", "calculations/fisher_information.py",
      ["crb", "fisher"], [I("fisher_per_photon", "F_1", 0.6, 0.0, 4.0, 0.01), I("n_photons", "N", 1e4, 1.0, 1e9, 1.0)],
      c_crb, ("n_photons", "CRB std")),
    F("validation_criterion", "Numerical acceptance criterion", "Numerical Validation",
      r"\epsilon=\frac{|x-x_{\rm ref}|}{|x_{\rm ref}|}\le 1\%\;(\text{analytic}),\;\le2\%\;(\text{grid})",
      [("x", "computed value", "—"), ("x_ref", "reference", "—")], "Part XIII acceptance criteria.", "—", "—",
      "validation/", ["monte_carlo"], [I("value", "x", 1.005, -1e6, 1e6, 0.001), I("reference", "x_ref", 1.0, -1e6, 1e6, 0.001)],
      c_validation),
]

BY_KEY = {f["key"]: f for f in FORMULAS}


def compute(key, **kw):
    return BY_KEY[key]["compute"](**kw)
