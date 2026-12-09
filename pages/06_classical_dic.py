import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models import classical_dic as ch4
from calculations.image_metrics import rmse, bias
from calculations import fisher_information as fi
from utils import session_state as ss
from utils.visualization import image, show, explain, accounting_table

st.title("🌗 Channel 4 — Classical Differential Interference Contrast (DIC)")
st.caption("The reference channel for quantum phase imaging: same aperture, shear, phase-offset programme, sample dose "
           "and acquisition-time accounting as Ch5.")

cfg = ss.noise_sidebar("ch4", show=("dose", "eta", "bg", "dark", "readout", "detector"))
rng = ss.seed_input("ch4seed")
with st.sidebar:
    st.markdown("### DIC settings")
    shear = st.select_slider("Shear s (µm)", [0.2, 0.3, 0.4, 0.5, 0.6, 0.8], value=cfg.shear_um)
    prog = st.radio("Phase-offset programme", ["4-step (0, π/2, π, 3π/2)", "2-step (±π/2)", "single bias π/2"])
    V = st.slider("Classical visibility V", 0.70, 1.00, float(cfg.noise.visibility_classical), 0.01)
    drift = st.select_slider("Phase drift (rad RMS / setting)", [0.0, 0.02, 0.05, 0.1], value=cfg.noise.phase_drift_rad)
    n_unc = st.slider("Repetitions for CI", 5, 40, 15)
offs = {"4-step (0, π/2, π, 3π/2)": (0.0, np.pi / 2, np.pi, 3 * np.pi / 2),
        "2-step (±π/2)": (np.pi / 2, 3 * np.pi / 2), "single bias π/2": (np.pi / 2,)}[prog]
cfg = cfg.with_(shear_um=float(shear), phase_offsets=offs, noise_visibility_classical=float(V),
                noise_phase_drift_rad=float(drift))
ss.set_cfg(cfg)
ph, roi = ss.phantom(), ss.roi()
f = ss.dic_fields()
prep = ch4.prepare(ph, cfg, f)
r = ch4.acquire(prep, ph, cfg, rng, roi=roi["cell"])
truth = f["truth_dphi"]
errs = [rmse(ch4.acquire(prep, ph, cfg, np.random.default_rng(cfg.seed + 7 + i), roi=roi["cell"])["dphi_hat"], truth, roi["cell"])
        for i in range(n_unc)]
q = np.sqrt(np.mean(np.square(errs)))
boot = [np.sqrt(np.mean(np.square(np.random.default_rng(i).choice(errs, len(errs))))) for i in range(500)]

m = st.columns(4)
m[0].metric("Phase RMSE (rad, cell ROI)", f"{rmse(r['dphi_hat'], truth, roi['cell']):.4f}")
m[1].metric(f"RMSE over {n_unc} reps [95 % CI]", f"{q:.4f}", f"[{np.quantile(boot, .025):.4f}, {np.quantile(boot, .975):.4f}]", delta_color="off")
m[2].metric("Bias (rad)", f"{bias(r['dphi_hat'], truth, roi['cell']):+.4f}")
m[3].metric("Photons / pixel / setting", f"{prep['n']:.3g}")

t = st.tabs(["Phase difference & DIC image", "Estimation", "Fisher information", "Photon accounting"])
with t[0]:
    c = st.columns(3)
    with c[0]:
        show(image(f["dphi_hr"], f"True δφ = φ(r+s/2) − φ(r−s/2), s = {shear} µm", unit="rad", cmap="RdBu"))
    with c[1]:
        show(image(np.angle(f["X1"]), "Ideal image-plane phase arg(a b*) (NA-limited)", unit="rad", cmap="RdBu"))
    with c[2]:
        show(image(r["dic_image"], "DIC intensity (N₊ − N₋)/(N₊ + N₋), first offset", cmap="Greys"))
with t[1]:
    c = st.columns(2)
    with c[0]:
        show(image(r["dphi_hat"], "ML reconstruction δφ̂", unit="rad", cmap="RdBu", zmin=-0.4, zmax=0.4))
    with c[1]:
        show(image(r["dphi_hat"] - truth, "Error δφ̂ − δφ", unit="rad", cmap="RdBu", zmin=-0.5, zmax=0.5))
with t[2]:
    d = np.linspace(-np.pi / 2, np.pi / 2, 300)
    F = np.mean([fi.analytic_classical_dic(d, th, V, cfg.noise.eta) for th in offs], 0)
    fig = go.Figure(go.Scatter(x=d, y=F, name="F per photon (offset-averaged)"))
    fig.update_layout(height=320, xaxis_title="δφ (rad)", yaxis_title="Fisher information per photon (1/rad²)",
                      title=f"Full-outcome Fisher information, η = {cfg.noise.eta}, V = {V}")
    show(fig)
    n_pix_dose = prep["n"] * prep["n_set"]
    st.markdown(f"Cramér–Rao bound at δφ ≈ 0 for {n_pix_dose:.3g} photons/pixel: "
                f"σ ≥ {fi.crb(F[150] * n_pix_dose):.4f} rad (unbiased estimators only).")
with t[3]:
    accounting_table(r["accounting"], cfg.optics.wavelength_um)

explain(["dic", "phase_difference", "visibility", "mle", "fisher", "crb"], ["dic_phase_difference", "dic_ports", "fisher_dic", "crb"])
