import numpy as np
import streamlit as st

from models import cell_phantom as cp
from utils import session_state as ss
from utils.visualization import image, show, explain

st.title("🧫 Synthetic Cell Phantom Generator")
st.caption("A mathematical optical phantom — not a biological specimen; values are synthetic test conditions, "
           "not measured HeLa properties. All five channels use this phantom.")

cfg = ss.get_cfg()
ov = ss.get_phantom_overrides()

with st.sidebar:
    st.markdown("### Scene")
    scene = st.radio("Scene class", cp.SCENES, index=cp.SCENES.index(cfg.scene),
                     format_func=lambda s: {"absorption": "A. Absorption-dominant", "phase": "B. Phase-dominant",
                                            "mixed": "C. Mixed contrast"}[s])
    if st.button("Reset to preset"):
        ov.clear()
    base = cp.preset(scene)
    st.markdown("### Geometry")
    ov["cell_diam_um"] = st.slider("Cell diameter (µm)", 15.0, 30.0, float(ov.get("cell_diam_um", base.cell_diam_um)), 0.5)
    ov["nucleus_diam_um"] = st.slider("Nucleus diameter (µm)", 5.0, 12.0, float(ov.get("nucleus_diam_um", base.nucleus_diam_um)), 0.5)
    ov["test_separation_um"] = st.slider("Test-disk separation (µm, centre–centre)", 0.25, 3.0,
                                         float(ov.get("test_separation_um", base.test_separation_um)), 0.05,
                                         help="Disks of 2 µm diameter; separations < 2 µm make them overlap.")
    ov["test_disk_diam_um"] = st.slider("Test-disk diameter (µm)", 0.5, 3.0, float(ov.get("test_disk_diam_um", base.test_disk_diam_um)), 0.1)
    st.markdown("### Optical properties")
    ov["a_test"] = st.slider("Test-disk absorption A", 0.0, 0.20, float(ov.get("a_test", base.a_test)), 0.005)
    ov["a_nucleus"] = st.slider("Nucleus absorption A", 0.0, 0.20, float(ov.get("a_nucleus", base.a_nucleus)), 0.005)
    ov["dn_nucleus"] = st.slider("Nucleus Δn", 0.0, 0.06, float(ov.get("dn_nucleus", base.dn_nucleus)), 0.001)
    ov["dn_cyto"] = st.slider("Cytoplasm Δn", 0.0, 0.04, float(ov.get("dn_cyto", base.dn_cyto)), 0.001)
    ov["cell_height_um"] = st.slider("Max cell thickness (µm)", 1.0, 8.0, float(ov.get("cell_height_um", base.cell_height_um)), 0.1)
    lam = st.radio("Wavelength", [0.810, 0.532], index=0 if cfg.optics.wavelength_um == 0.810 else 1,
                   format_func=lambda v: f"{v * 1e3:.0f} nm" + (" (main)" if v == 0.81 else " (control)"))
    grid = st.radio("Grid", [256, 512], horizontal=True, index=0 if cfg.optics.grid_n == 256 else 1)

ss.set_cfg(cfg.with_(scene=scene, optics_wavelength_um=lam, optics_grid_n=grid, optics_det_bin=grid // 64))
ph = ss.phantom()
roi = ss.roi()

m1, m2, m3, m4 = st.columns(4)
m1.metric("max absorption A", f"{ph['A'].max():.3f}")
m2.metric("max phase φ (rad)", f"{ph['phi'].max():.3f}")
m3.metric("grid / pixel", f"{ph['n']}² / {ph['dx']:.3f} µm")
m4.metric("phase rescale", f"{ph['phase_scale']:.3f}", help="< 1 if the phase was scaled to stay ≤ 1.5 rad")

tabs = st.tabs(["Geometry & masks", "Absorption / transmittance", "Index & phase", "Complex transmission", "Test targets & ROIs"])
with tabs[0]:
    c = st.columns(2)
    geo = ph["membrane"] * 1 + ph["nucleus"] * 2 + ph["organelles"] * 3 + ph["test_disks"] * 4
    with c[0]:
        show(image(geo, "Cell geometry (1 membrane, 2 nucleus, 3 organelles, 4 test disks)", cmap="Turbo"))
    with c[1]:
        show(image(ph["cell"], "Cell mask", cmap="Greys"))
with tabs[1]:
    c = st.columns(2)
    with c[0]:
        show(image(ph["A"], "Absorption probability A(r)", unit="A", cmap="Magma"))
    with c[1]:
        show(image(ph["T"], "Power transmittance T(r) = 1 − A − S", unit="T", cmap="Greys"))
with tabs[2]:
    c = st.columns(2)
    with c[0]:
        show(image(1.337 + ph["dn"], "Refractive index n = n_medium + Δn (n_medium = 1.337, illustrative)", unit="n"))
    with c[1]:
        show(image(ph["phi"], "Phase delay φ = 2πΔn d/λ", unit="rad", cmap="Twilight"))
    show(image(ph["d"], "Thickness d(r)", unit="µm", cmap="Cividis"))
with tabs[3]:
    c = st.columns(2)
    with c[0]:
        show(image(np.abs(ph["t"]), "|t| = √T", cmap="Greys"))
    with c[1]:
        show(image(np.angle(ph["t"]), "arg t = φ", unit="rad", cmap="Twilight"))
with tabs[4]:
    c = st.columns(2)
    with c[0]:
        show(image(ph["disk1"] + 2 * ph["disk2"], f"Two-feature resolution target (separation {ov['test_separation_um']} µm)", cmap="Turbo"))
    with c[1]:
        r = roi["cell"] * 1 + roi["test"] * 2 + roi["test_bg"] * 3
        show(image(r.astype(float), "Detector-level ROIs (1 cell, 2 test feature, 3 local background)", cmap="Turbo"))
    st.caption(f"ROI sizes: cell {roi['cell'].sum()} px, test {roi['test'].sum()} px, background ring {roi['test_bg'].sum()} px "
               f"(detector pixel {cfg.optics.det_pixel_um:.2f} µm).")

explain(["complex_transmission", "absorption", "phase", "refractive_index"], ["complex_transmission", "phase_delay"])
st.download_button("Download phantom parameters (JSON)", data=__import__("json").dumps(ph["params"].to_dict(), indent=2, default=str),
                   file_name=f"phantom_{scene}.json")
