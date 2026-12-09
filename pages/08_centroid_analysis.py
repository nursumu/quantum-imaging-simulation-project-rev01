import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import coherent_imaging as ch1
from calculations import centroid as cen
from calculations.image_metrics import rmse, bias
from utils import session_state as ss
from utils.visualization import image, show, explain

st.title("🎯 Centroid & Conditional Position Analysis (secondary, H3)")
st.caption("Secondary analyses of the SAME two-photon event records of the balanced QMC architecture (both photons "
           "cross the sample). Joint detection probability on the 64 × 64 detector grid per photon "
           "(4096² pixel pairs, ≈134 MB). Rejected events and their photon/time costs remain in the accounting.")

cfg = ss.noise_sidebar("cen", show=("dose", "eta"))
with st.sidebar:
    delta = st.slider("Acceptance radius δ (µm)", 0.4, 6.0, 1.6, 0.2)
    seed = st.number_input("Seed", 0, 10**9, cfg.seed)
ph, roi = ss.phantom(), ss.roi()
prep = ss.qmc_prep(want_joint=True)
P = prep["joint"]
pitch = cfg.optics.det_pixel_um
m = cfg.optics.det_n


@st.cache_data(show_spinner="Computing exact calibration maps from the joint probability…", max_entries=8)
def _expect(key, delta, which):
    from utils.session_state import qmc_prep
    pr = qmc_prep(want_joint=True)
    if which == "blank":
        from quantum.joint_probability import joint_reduced
        from models.biphoton_qmc import params_from
        c = ss.get_cfg()
        P0 = joint_reduced(np.ones_like(ss.phantom()["t"]), c.optics.fov_um, c.optics.wavelength_um, c.optics.na,
                           params_from(c), m=c.optics.det_n, both=True)
        out = cen.expected_maps(P0, c.optics.det_pixel_um, delta)
        del P0
        return out
    return cen.expected_maps(pr["joint"], ss.get_cfg().optics.det_pixel_um, delta)


key = ss.phantom_key() + str(cfg.biphoton_sigma_um)
exp0 = _expect(key, float(delta), "blank")
n_pairs = cfg.dose / 2
truth = ch1.prepare(ph, cfg)["truth_T"]
rec = cen.simulate_records(P, n_pairs, cfg.noise.eta, np.random.default_rng(int(seed)), m)
maps, rel, acc = cen.event_maps(rec, pitch, delta)
est = cen.reconstruct_all(maps, None, exp0, n_pairs, cfg.noise.eta)

c = st.columns(5)
c[0].metric("Pairs emitted (dose/2)", f"{n_pairs:.3g}")
c[1].metric("Transmitted & collected", f"{rec['n_tc']:.3g}")
c[2].metric("Two-photon events", f"{rec['n_two']:.3g}", f"{rec['n_two'] / n_pairs:.1%} of pairs", delta_color="off")
c[3].metric("Accepted |r1−r2|<δ", f"{int(acc.sum())}", f"rejected {int((~acc).sum())}", delta_color="off")
c[4].metric("Single-photon events", f"{rec['n_one']}")

t = st.tabs(["Distributions", "Reconstructions", "Error table", "Loss sensitivity"])
with t[0]:
    cc = st.columns(2)
    with cc[0]:
        f = go.Figure([go.Histogram(x=rel, nbinsx=60, name="all two-photon events")])
        f.add_vline(x=delta, line_dash="dash", annotation_text="δ")
        f.update_layout(height=320, xaxis_title="|r₁ − r₂| (µm)", yaxis_title="events",
                        title="Relative-position distribution")
        show(f)
    with cc[1]:
        show(image(maps["C"], "Centroid distribution (all two-photon events)", unit="events"))
    cc = st.columns(2)
    with cc[0]:
        show(image(maps["B"], "Accepted events (binned at centroid)", unit="events"))
    with cc[1]:
        show(image(maps["C"] - maps["B"], "Rejected events (binned at centroid)", unit="events", cmap="Inferno"))
lab = {"A": "A full joint", "B": f"B selected (δ={delta} µm)", "C": "C centroid", "D": "D two-photon-only centroid",
       "E": "E single-photon-inclusive"}
with t[1]:
    cc = st.columns(3)
    for i, k in enumerate(["A", "B", "E"]):
        with cc[i]:
            show(image(est[k], lab[k], cmap="Greys", zmin=0.6, zmax=1.2))
    show(image(truth, "Ground truth T", cmap="Greys", zmin=0.6, zmax=1.2), key="gt")
with t[2]:
    used = dict(A=rec["n_two"], B=int(acc.sum()), C=rec["n_two"], D=rec["n_two"], E=rec["n_two"] + rec["n_one"])
    rows = [dict(estimator=lab[k], RMSE=rmse(est[k], truth, roi["cell"]), bias=bias(est[k], truth, roi["cell"]),
                 events_used=used[k], accepted_rate=used[k] / max(rec["n_two"] + rec["n_one"], 1),
                 information_efficiency=used[k] / n_pairs) for k in "ABCDE"]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("information_efficiency = events used / pairs emitted (all emitted pairs cost sample dose and time). "
               "A narrower δ discards events: lower count, possibly lower blur — never free information.")
with t[3]:
    if st.button("Run loss sweep (η = 0.3 … 0.9, 5 repetitions each)"):
        rows = []
        for eta in (0.3, 0.5, 0.7, 0.9):
            for rep in range(5):
                rr = cen.simulate_records(P, n_pairs, eta, np.random.default_rng(1000 * rep + int(eta * 10)), m)
                mp, _, _ = cen.event_maps(rr, pitch, delta)
                e = cen.reconstruct_all(mp, None, exp0, n_pairs, eta)
                for k in "ABCE":
                    rows.append(dict(eta=eta, estimator=lab[k], rmse=rmse(e[k], truth, roi["cell"])))
        df = pd.DataFrame(rows).groupby(["eta", "estimator"]).rmse.apply(lambda x: np.sqrt(np.mean(x**2))).reset_index()
        f = go.Figure([go.Scatter(x=d.eta, y=d.rmse, name=k, mode="lines+markers") for k, d in df.groupby("estimator")])
        f.update_layout(height=340, xaxis_title="η", yaxis_title="RMSE of T (cell ROI)", yaxis_type="log",
                        title=f"Sensitivity to photon loss (dose {cfg.dose:.0e}, n = 5 per point)")
        show(f)
        st.caption("The two-photon estimators (A–D) scale with η²; only E recovers part of the lost information "
                   "through single-photon events. Centroid analysis does NOT remove the η² penalty.")

explain(["centroid", "conditional_selection", "photon_loss"], ["centroid", "pair_detection"])
