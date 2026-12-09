import json

import streamlit as st

from calculations.monte_carlo import CHANNELS
from experiments import experiment_manager as em
from utils import export as ex

st.title("📁 Results & Reports")
exps = em.list_experiments()
if not exps:
    st.info("No experiments yet.")
    st.stop()
eid = st.selectbox("Experiment", [e["id"] for e in exps],
                   format_func=lambda i: next(f"{e['name']} · {i} · {e['status']}" for e in exps if e["id"] == i))
meta = em.load_meta(eid)
cfg = json.loads((em.path(eid) / "config.json").read_text())
S, CH, RAW, ACC = (em.load_table(eid, n) for n in ("summary", "channels", "raw_reps", "accounting"))

c = st.columns(4)
c[0].metric("Conditions analysed", S.cond.nunique() if not S.empty else 0)
c[1].metric("MC repetitions", cfg["n_mc"])
c[2].metric("Seed", cfg["seed"])
c[3].metric("Status", meta["status"])

st.subheader("Downloads")
d = st.columns(4)
d[0].download_button("Monte Carlo results (CSV)", ex.csv_bytes(RAW), f"{eid}_raw_reps.csv", disabled=RAW.empty)
d[1].download_button("CI / comparison table (CSV)", ex.csv_bytes(S), f"{eid}_summary.csv", disabled=S.empty)
d[2].download_button("Channel RMSE table (CSV)", ex.csv_bytes(CH), f"{eid}_channels.csv", disabled=CH.empty)
d[3].download_button("Photon accounting (CSV)", ex.csv_bytes(ACC), f"{eid}_accounting.csv", disabled=ACC.empty)
d = st.columns(4)
d[0].download_button("Parameter configuration (JSON)", ex.json_bytes(cfg), f"{eid}_config.json")
d[1].download_button("Reproducibility metadata (JSON)", ex.json_bytes(meta), f"{eid}_meta.json")
val = em.validation_status()
rep = ex.report_markdown(meta, cfg, S, val)
d[2].download_button("Scientific summary report (Markdown)", rep.encode(), f"{eid}_report.md")

st.subheader("Publication figure (PNG)")
if not CH.empty:
    c = st.columns(5)
    metric = c[0].selectbox("Metric", sorted(CH.metric.unique()))
    x = c[1].selectbox("x-axis", ["dose", "eta", "bg"])
    scene = c[2].selectbox("Scene", sorted(CH.scene.unique()))
    others = [v for v in ("dose", "eta", "bg") if v != x]
    f1 = c[3].selectbox(others[0], sorted(CH[others[0]].unique()))
    f2 = c[4].selectbox(others[1], sorted(CH[others[1]].unique()))
    chans = st.multiselect("Channels", sorted(CH[CH.metric == metric].channel.unique()),
                           default=[k for k in sorted(CH[CH.metric == metric].channel.unique()) if k != "ch2_cov"],
                           format_func=lambda k: CHANNELS.get(k, k))
    fig = ex.figure_rmse_vs(CH, x, metric, {"scene": scene, others[0]: f1, others[1]: f2}, chans, cfg["n_mc"],
                            f"· λ={cfg['optics']['wavelength_um'] * 1e3:.0f} nm, NA={cfg['optics']['na']}, T={cfg['acq_time_s']} s")
    png = ex.fig_png(fig)
    st.image(png)
    st.download_button("Download PNG (220 dpi)", png, f"{eid}_{metric}_vs_{x}.png")

st.subheader("Scientific summary (preview)")
st.markdown(rep)
