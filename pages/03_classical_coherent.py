import numpy as np
import streamlit as st

from models import coherent_imaging as ch1
from calculations.image_metrics import rmse, cnr
from utils import session_state as ss
from utils.visualization import image, show, explain, accounting_table

st.title("💡 Channel 1 — Classical Coherent Intensity Imaging")
st.caption("Plane-wave illumination → thin-sample multiplication → finite-NA coherent imaging (Angular Spectrum "
           "Method / pupil) → pixel integration → Poisson detection with background, dark counts and readout (cameras).")

cfg = ss.noise_sidebar("ch1")
rng = ss.seed_input("ch1seed")
n_unc = st.sidebar.slider("Repetitions for uncertainty map", 5, 50, 20)
ph = ss.phantom()
roi = ss.roi()

prep = ch1.prepare(ph, cfg)
res = ch1.acquire(prep, ph, cfg, rng)
reps = np.array([ch1.acquire(prep, ph, cfg, np.random.default_rng(cfg.seed + 1000 + i))["T_hat"] for i in range(n_unc)])

m = st.columns(4)
m[0].metric("Image RMSE (T, cell ROI)", f"{rmse(res['T_hat'], prep['truth_T'], roi['cell']):.4f}")
A_t = 1 - prep["truth_T"][roi["test"]].mean()
A_h = 1 - res["T_hat"][roi["test"]].mean()
m[1].metric("Test-feature absorption", f"{A_h:.3f}", f"truth {A_t:.3f}", delta_color="off")
m[2].metric("CNR (test vs ring)", f"{cnr(1 - res['T_hat'], roi['test'], roi['test_bg']):.2f}")
m[3].metric("Mean counts / pixel", f"{res['counts'].mean():.2f}")

t = st.tabs(["Optical fields", "Detection", "Reconstruction & uncertainty", "Photon accounting"])
with t[0]:
    c = st.columns(3)
    with c[0]:
        show(image(np.abs(prep["U_in"]) ** 2, "Input field |U_in|² (uniform plane wave)", cmap="Greys", zmin=0, zmax=1.2))
    with c[1]:
        show(image(np.abs(prep["U0"]), "Field after sample |U₀| = √T", cmap="Greys"))
    with c[2]:
        show(image(np.angle(prep["U0"]), "arg U₀ = φ", unit="rad", cmap="Twilight"))
    c = st.columns(2)
    with c[0]:
        show(image(np.abs(prep["U_img"]), "Imaged (propagated) field |U_img|", cmap="Greys"))
    with c[1]:
        show(image(prep["I"], "Ideal image-plane intensity I = |U_img|²", cmap="Greys"))
with t[1]:
    c = st.columns(3)
    with c[0]:
        show(image(res["mu"], "Expected signal counts μ_k", unit="counts"))
    with c[1]:
        show(image(res["counts"], "Detected counts N_k (one draw)", unit="counts"))
    with c[2]:
        lv = res["levels"]
        st.markdown(f"""
**Noise budget per pixel (this acquisition)**
- signal (blank, mean): {cfg.noise.eta * prep['n_px']:.3g}
- background: {lv.bg_per_px:.3g}
- dark: {lv.dark_per_px:.3g}
- readout σ: {lv.readout_e:.3g} e⁻ ({'camera' if cfg.noise.detector == 'camera' else 'photon counter – no readout'})
""")
with t[2]:
    c = st.columns(3)
    with c[0]:
        show(image(prep["truth_T"], "Ground truth T (pixel-averaged)", cmap="Greys", zmin=0.75, zmax=1.05))
    with c[1]:
        show(image(res["T_hat"], "Reconstruction T̂ = (N − ⟨b+d⟩)/(η n)", cmap="Greys", zmin=0.75, zmax=1.05))
    with c[2]:
        show(image(reps.std(0), f"Per-pixel std over {n_unc} repetitions", unit="σ(T̂)", cmap="Inferno"))
    st.caption("Ground truth is the object transmittance; the difference to the ideal image-plane intensity is the "
               "optical (coherent-imaging) bias, which is part of the measurement error.")
with t[3]:
    accounting_table(res["accounting"], cfg.optics.wavelength_um)

explain(["coherent_imaging", "asm", "numerical_aperture", "poisson", "detection_efficiency"],
        ["asm", "pupil_cutoff", "detector_counts", "poisson"])
