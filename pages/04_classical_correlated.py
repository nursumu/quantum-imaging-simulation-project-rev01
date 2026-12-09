import numpy as np
import streamlit as st

from models import coherent_imaging as ch1, classical_correlation as ch2
from calculations.image_metrics import rmse
from utils import session_state as ss
from utils.visualization import image, show, explain, accounting_table

st.title("🔀 Channel 2 — Classical Correlated Two-Beam Control")
st.caption("Pseudo-thermal source: a common positive random modulation m_f = (1 − c) + c·speckle is copied into a "
           "signal arm (through the sample) and a reference arm (no sample). Poisson detection conditioned on the "
           "classical intensity. Reference photons are NOT sample dose.")

cfg = ss.noise_sidebar("ch2")
rng = ss.seed_input("ch2seed")
with st.sidebar:
    st.markdown("### Correlation settings")
    c = st.slider("Common-modulation contrast c (0 = no-fluctuation control)", 0.0, 1.0, float(cfg.corr_contrast), 0.05)
    F = st.slider("Frames", 10, 400, int(cfg.corr_frames), 10)
    lc = st.slider("Speckle correlation length ℓ_c (µm)", 0.8, 8.0, 2.0, 0.2)
cfg = cfg.with_(corr_contrast=c, corr_frames=F)
ss.set_cfg(cfg)
ph, roi = ss.phantom(), ss.roi()
p1 = ch1.prepare(ph, cfg)
p2 = ch2.prepare(ph, cfg, p1)
r = ch2.acquire(p2, ph, cfg, rng, corr_len_um=lc)

m = st.columns(4)
m[0].metric("RMSE ratio estimator", f"{rmse(r['T_ratio'], p1['truth_T'], roi['cell']):.4f}")
m[1].metric("RMSE covariance estimator", f"{rmse(r['T_cov'], p1['truth_T'], roi['cell']):.4f}" if r["cov_valid"] else "n/a (c = 0)")
m[2].metric("Signal / background per frame", f"{r['sbr']:.3g}")
m[3].metric("mean g2_sr", f"{np.nanmean(r['g2_sr']):.3f}", help="Classical bound: g2_sr ≤ √(g2_ss g2_rr)")

t = st.tabs(["Beams & fluctuations", "Correlation maps", "Reconstruction", "Photon accounting"])
with t[0]:
    cc = st.columns(3)
    with cc[0]:
        show(image(r["Ns"][0], "Signal beam counts, frame 1", unit="counts"))
    with cc[1]:
        show(image(r["Nr"][0], "Reference beam counts, frame 1", unit="counts"))
    with cc[2]:
        show(image(r["m"][0], "Common modulation m₁(r)", cmap="Inferno"))
    show(image(r["Ns"][0] - r["Ns"].mean(0), "Intensity fluctuation ΔI_s (frame 1)", cmap="RdBu"))
with t[1]:
    cc = st.columns(2)
    with cc[0]:
        show(image(r["cov"], "Cross-covariance C_sr(x,y) = ⟨ΔN_s ΔN_r⟩", unit="counts²", cmap="RdBu"))
    with cc[1]:
        show(image(r["g2_sr"], "Normalised correlation g2_sr", cmap="Viridis"))
with t[2]:
    cc = st.columns(3)
    with cc[0]:
        show(image(p1["truth_T"], "Ground truth T", cmap="Greys", zmin=0.75, zmax=1.05))
    with cc[1]:
        show(image(r["T_ratio"], "Differential (ratio) estimator", cmap="Greys", zmin=0.75, zmax=1.05))
    with cc[2]:
        if r["cov_valid"]:
            show(image(r["T_cov"], "Covariance estimator", cmap="Greys", zmin=0.5, zmax=1.3))
        else:
            st.info("No common fluctuations (c = 0): the covariance carries no object information — this is the control.")
with t[3]:
    accounting_table(r["accounting"], cfg.optics.wavelength_um)

explain(["covariance", "speckle", "g2", "classical_correlation_limits", "reference_beam"], ["covariance", "g2"])
