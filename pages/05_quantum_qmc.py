import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import biphoton_qmc as ch3, coherent_imaging as ch1
from quantum.biphoton_state import psi_1d, BiphotonParams, gsm_parameters
from quantum.entanglement import diagnostics
from quantum.schmidt_decomposition import schmidt, analytic_schmidt_number
from quantum.coincidence_detection import simulate_time_tags
from calculations.image_metrics import rmse
from utils import session_state as ss
from utils.visualization import image, show, explain, accounting_table

st.title("⚛️ Channel 3 — N = 2 Biphoton Coincidence Microscopy (QMC)")
st.caption("Double-Gaussian biphoton state → sample interaction in one or both arms → finite-NA imaging of each photon "
           "→ joint detection, η_s η_i loss, window efficiency, accidentals, background. No correlated random arrays "
           "are used to imitate entanglement: all probabilities come from Ψ(r_s, r_i).")

cfg = ss.noise_sidebar("ch3", show=("dose", "eta", "bg", "dark"))
rng = ss.seed_input("ch3seed")
with st.sidebar:
    st.markdown("### Biphoton & coincidence")
    mode = st.radio("Architecture", ["both", "heralded"], index=0 if cfg.qmc_mode == "both" else 1,
                    format_func=lambda m: "Balanced: both photons cross the sample" if m == "both" else "Heralded: idler bypasses the sample")
    sc = st.select_slider("Pair correlation width σ_c (µm)", [0.5, 0.75, 1.0, 1.5, 2.0], value=cfg.biphoton_sigma_um)
    win = st.select_slider("Coincidence window Δt (ns)", [0.1, 0.3, 1.0, 3.0, 10.0], value=cfg.noise.coinc_window_ns)
    jit = st.select_slider("Timing jitter σ_j (ns RMS)", [0.0, 0.05, 0.1, 0.3, 1.0], value=cfg.noise.jitter_ns)
cfg = cfg.with_(qmc_mode=mode, biphoton_sigma_um=float(sc), noise_coinc_window_ns=float(win), noise_jitter_ns=float(jit))
ss.set_cfg(cfg)
ph, roi = ss.phantom(), ss.roi()
prep = ss.qmc_prep()
truth = ch1.prepare(ph, cfg)["truth_T"]
r = ch3.acquire(prep, ph, cfg, rng, mode=mode)

m = st.columns(5)
m[0].metric("Image RMSE (T)", f"{rmse(r['T_hat'], truth, roi['cell']):.4f}")
m[1].metric("True coincidences", f"{r['true_mean'].sum():.3g}")
m[2].metric("Accidentals", f"{r['acc_mean'].sum():.3g}")
m[3].metric("CAR", f"{r['car']:.3g}", help="coincidence-to-accidental ratio")
m[4].metric("Window efficiency f_w", f"{r['fw']:.3f}")
if r["mean_pairs_per_window"] > 0.1:
    st.warning(f"Multi-pair regime: {r['mean_pairs_per_window']:.2g} pairs per window.")

t = st.tabs(["Quantum state", "Detection maps", "Reconstruction", "H4 controls", "Time-tag validation", "Photon accounting"])
with t[0]:
    p = BiphotonParams(cfg.biphoton_pump_um, cfg.biphoton_sigma_um)
    sP = BiphotonParams(5.0, cfg.biphoton_sigma_um)
    psi = psi_1d(256, 40.0, sP)
    d = diagnostics(psi, 40 / 256)
    c = st.columns(2)
    with c[0]:
        x = (np.arange(256) - 128 + 0.5) * 40 / 256
        f = go.Figure(go.Heatmap(z=np.abs(psi) ** 2, x=x, y=x, colorbar=dict(title="P")))
        f.update_layout(title="Joint position probability |Ψ(x_s,x_i)|² (σ_p = 5 µm display state)", height=380,
                        xaxis_title="x_i (µm)", yaxis_title="x_s (µm)")
        show(f)
    with c[1]:
        lam, _, _ = schmidt(psi)
        f = go.Figure(go.Bar(x=np.arange(1, 41), y=lam[:40]))
        f.update_layout(title="Schmidt spectrum λ_k (1D)", height=380, xaxis_title="k", yaxis_title="λ_k")
        show(f)
    sI, ell = gsm_parameters(p)
    st.markdown(f"""
| Quantity (display state σ_p = 5 µm) | Value |
|---|---|
| normalisation Σ\|Ψ\|² | {d['normalisation']:.6f} |
| Schmidt number K (1D, numeric / analytic) | {d['schmidt_number']:.3f} / {analytic_schmidt_number(5.0, cfg.biphoton_sigma_um):.3f} |
| entanglement entropy (bits, 1D) | {d['entropy_bits']:.3f} |
| reduced-state purity | {d['purity_reduced']:.4f} |
| EPR product Var(x_s−x_i)·Var(k_s+k_i) | {d['epr_product']:.4g} ({'< 1 → entangled' if d['epr_entangled'] else '≥ 1: not certified'}) |

**Simulation state** (σ_p = {cfg.biphoton_pump_um} µm): K_1D = {analytic_schmidt_number(cfg.biphoton_pump_um, cfg.biphoton_sigma_um):.1f},
K_2D ≈ {analytic_schmidt_number(cfg.biphoton_pump_um, cfg.biphoton_sigma_um, 2):.0f}; reduced one-photon state = Gaussian Schell model with
intensity width σ_I = {sI:.2f} µm and coherence length ℓ = {ell:.2f} µm. A full 256²×256² complex128 amplitude would need
64 GiB; the heralded marginal is computed exactly by a GSM tilt sum ({prep['gsm_info']['n_tilts']} tilts,
captured weight {prep['gsm_info']['captured_weight']:.4f}).
""")
with t[1]:
    c = st.columns(3)
    with c[0]:
        show(image(r["singles"], "Signal-arm single-photon counts", unit="counts"))
    with c[1]:
        show(image(r["coinc"], "Coincidence map (true + accidental)", unit="counts"))
    with c[2]:
        show(image(r["acc_mean"], "Accidental coincidence map (expected)", unit="counts", cmap="Inferno"))
    show(image(prep["envelope"] / prep["envelope"].max(), "Pair illumination envelope (idler/signal marginal shape)", cmap="Greys"))
with t[2]:
    c = st.columns(3)
    with c[0]:
        show(image(truth, "Ground truth T", cmap="Greys", zmin=0.75, zmax=1.05))
    with c[1]:
        lab = "√((C − Â)/(N η² f_w C₀))" if mode == "both" else "(C − Â)/(N η_s η_i f_w C₀)"
        show(image(r["T_hat"], f"Reconstruction T̂ = {lab}", cmap="Greys", zmin=0.75, zmax=1.05))
    with c[2]:
        nf = np.sqrt(np.clip(prep["coinc_both"] / prep["coinc_both0"], 0, None)) if mode == "both" else prep["coinc_heralded"] / prep["coinc_heralded0"]
        show(image(nf, "Noise-free coincidence-based T (model bias only)", cmap="Greys", zmin=0.75, zmax=1.05))
    st.caption("With finite σ_c the partner photon samples T up to ~σ_c away, so the 'both' contrast is ⟨T(r_s)T(r_i)⟩, "
               "not exactly T(r)²: small features lose contrast. This is physics, and counts as error.")
with t[3]:
    rows = []
    for v in ("entangled", "separable", "product"):
        rr = ch3.acquire(prep, ph, cfg, np.random.default_rng(cfg.seed), mode="both", variant=v)
        rows.append(dict(state=v, image_RMSE=rmse(rr["T_hat"], truth, roi["cell"]),
                         test_A=1 - rr["T_hat"][roi["test"]].mean(), true_coinc=rr["true_mean"].sum()))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown("""
* **entangled** — the modelled pure biphoton state (two-photon coherence; coherent-like imaging of each photon).
* **separable (correlated)** — classical mixture with the same near-field position correlations |Ψ|² but no
  two-photon coherence (incoherent imaging). Same photon budget, detectors and window.
* **product** — Schmidt rank 1, uncorrelated photons: the coincidence image ∝ T(r) instead of T².
Gain attributable to entanglement = entangled vs separable (paired comparison in the core sweep, H4).
""")
with t[4]:
    st.markdown("Event-level time-tag simulation vs the analytic accidental and true-coincidence rates.")
    if st.button("Run time-tag simulation (≈1 s)"):
        tt = simulate_time_tags(2e4, cfg.noise.eta, cfg.noise.eta, 2e5, 2e5, 1.0, cfg.noise.coinc_window_ns,
                                cfg.noise.jitter_ns, np.random.default_rng(cfg.seed))
        st.json({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in tt.items()})
with t[5]:
    accounting_table(r["accounting"], cfg.optics.wavelength_um)

explain(["biphoton", "entanglement", "schmidt", "coincidence_detection", "accidental_coincidences", "photon_loss",
         "entanglement_witness"], ["pair_detection", "accidental_rate", "window_eff", "schmidt_number", "epr_witness"])
