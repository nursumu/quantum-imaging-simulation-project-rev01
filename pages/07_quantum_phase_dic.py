import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import classical_dic as ch4, quantum_phase_dic as ch5
from calculations.image_metrics import rmse
from calculations.phase_estimation import analytic_conditional_probs
from calculations import fisher_information as fi
from utils import session_state as ss
from utils.visualization import image, show, explain, accounting_table

st.title("🌀 Channel 5 — N = 2 Quantum Phase / DIC")
st.caption("Path-NOON state (|2,0⟩ + e^{i2δφ}|0,2⟩)/√2 in the DIC shear arms. Compared with classical DIC (Ch4) at "
           "equal sample dose (2 photons per pair) and equal time — never only with intensity imaging.")

cfg = ss.noise_sidebar("ch5", show=("dose", "eta", "bg", "dark"))
rng = ss.seed_input("ch5seed")
with st.sidebar:
    st.markdown("### Interferometer")
    Vq = st.slider("Two-photon visibility V_q", 0.70, 1.00, float(cfg.noise.visibility_quantum), 0.01)
    Vc = st.slider("Classical DIC visibility V_c (comparison)", 0.70, 1.00, float(cfg.noise.visibility_classical), 0.01)
    drift = st.select_slider("Phase drift (rad RMS / setting)", [0.0, 0.02, 0.05, 0.1], value=cfg.noise.phase_drift_rad)
    win = st.select_slider("Coincidence window (ns)", [0.1, 0.3, 1.0, 3.0, 10.0], value=cfg.noise.coinc_window_ns)
cfg = cfg.with_(noise_visibility_quantum=float(Vq), noise_visibility_classical=float(Vc),
                noise_phase_drift_rad=float(drift), noise_coinc_window_ns=float(win))
ss.set_cfg(cfg)
ph, roi = ss.phantom(), ss.roi()
f = ss.dic_fields()
p4 = ch4.prepare(ph, cfg, f)
p5 = ch5.prepare(ph, cfg, p4)
r5 = ch5.acquire(p5, ph, cfg, rng, roi=roi["cell"])
r4 = ch4.acquire(p4, ph, cfg, np.random.default_rng(cfg.seed + 1), roi=roi["cell"])
truth = f["truth_dphi"]

m = st.columns(4)
e5, e4 = rmse(r5["dphi_hat"], truth, roi["cell"]), rmse(r4["dphi_hat"], truth, roi["cell"])
m[0].metric("Quantum phase RMSE (rad)", f"{e5:.4f}")
m[1].metric("Classical DIC RMSE (rad)", f"{e4:.4f}")
m[2].metric("Ratio quantum / classical", f"{e5 / e4:.3f}", help="single draw — see Comparative Analysis for CIs")
m[3].metric("Pairs / pixel / setting", f"{p5['n_p']:.3g}")

t = st.tabs(["Fringes & probabilities", "Reconstruction", "Fisher information & visibility", "Outcome accounting"])
with t[0]:
    d = np.linspace(-np.pi, np.pi, 600)
    pq, mq = analytic_conditional_probs(d, np.pi / 2, Vq, 2)
    pc, mc = analytic_conditional_probs(d, np.pi / 2, Vc, 1)
    fig = go.Figure([go.Scatter(x=d, y=pq, name="N=2: p₊ (conditional on 2 photons)"),
                     go.Scatter(x=d, y=pc, name="classical: I₊/I", line=dict(dash="dot"))])
    fig.update_layout(height=320, xaxis_title="δφ (rad), θ = π/2", yaxis_title="probability",
                      title="Interference fringes: period π (N=2) vs 2π (classical)")
    show(fig)
    st.markdown("**Ideal conditional detection probability** p± = [1 ± V cos(2δφ + θ)]/2 applies only to two-photon "
                "events. With efficiency η, a pair gives two-photon / one-photon / zero-photon outcomes with "
                "probabilities q², 2q(1−q), (1−q)², q = ηT; only q² carries phase information.")
with t[1]:
    c = st.columns(3)
    with c[0]:
        show(image(np.angle(f["X2"]) / 2, "Ideal two-photon phase arg((ab*)²)/2", unit="rad", cmap="RdBu", zmin=-0.4, zmax=0.4))
    with c[1]:
        show(image(r5["dphi_hat"], "N=2 ML reconstruction", unit="rad", cmap="RdBu", zmin=-0.4, zmax=0.4))
    with c[2]:
        show(image(r4["dphi_hat"], "Classical DIC reconstruction (same dose)", unit="rad", cmap="RdBu", zmin=-0.4, zmax=0.4))
with t[2]:
    eta = np.linspace(0.05, 1, 96)
    fq = fi.analytic_noon2_per_pair(0.0, np.pi / 2, Vq, eta) / 2
    fc = fi.analytic_classical_dic(0.0, np.pi / 2, Vc, eta)
    fig = go.Figure([go.Scatter(x=eta, y=fq, name=f"N=2 per photon (V_q={Vq})"),
                     go.Scatter(x=eta, y=fc, name=f"classical per photon (V_c={Vc})")])
    fig.update_layout(height=320, xaxis_title="η", yaxis_title="Fisher information per photon (1/rad²)",
                      title="Visibility- and loss-dependent performance at the operating point δφ = 0, θ = π/2")
    show(fig)
    st.markdown(f"Break-even efficiency (Fisher per photon equal): **η* = V_c²/(2V_q²) = {Vc**2 / (2 * Vq**2):.3f}** "
                "(background-free). Above η* the N=2 channel carries more information per sample photon.")
    vv = np.linspace(0.7, 1.0, 31)
    fig2 = go.Figure(go.Scatter(x=vv, y=fi.analytic_noon2_per_pair(0.0, np.pi / 2, vv, cfg.noise.eta) / 2 /
                                fi.analytic_classical_dic(0.0, np.pi / 2, Vc, cfg.noise.eta)))
    fig2.update_layout(height=280, xaxis_title="V_q", yaxis_title="F_quantum / F_classical (per photon)",
                       title=f"Visibility vs Fisher ratio at η = {cfg.noise.eta}")
    show(fig2)
with t[3]:
    o = ch5.outcome_probs(1.0, cfg.noise.eta)
    st.dataframe(pd.DataFrame([dict(outcome=k, probability_per_pair_T1=v) for k, v in o.items()]), hide_index=True)
    accounting_table(r5["accounting"], cfg.optics.wavelength_um)

explain(["noon", "visibility", "photon_loss", "fisher", "dic"], ["noon_probs", "fisher_noon", "fisher_dic"])
