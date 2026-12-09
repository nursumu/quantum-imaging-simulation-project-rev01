import json

import pandas as pd
import streamlit as st

from experiments import experiment_manager as em
from experiments.reproducibility import ROOT
from utils.visualization import info_link

st.title("Computational Comparison of Classical and Quantum Optical Imaging Channels Using Synthetic Cell Models")
st.caption("Sentetik Hücre Modelleri Üzerinden Kuantum ve Klasik Optik Görüntüleme Kanallarının Hesaplamalı Karşılaştırılması · "
           "MSc thesis research platform · all results are computational")

st.markdown("""
**Research question.** Under identical sample conditions, equal total incident sample photon dose and equal total
acquisition time, under which optical-loss, background and contrast conditions can quantum correlations reduce
measurement error compared with classical imaging? Quantum superiority is **not assumed**; a methodologically valid
negative result is an acceptable outcome.
""")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Hypotheses")
    st.markdown("""
- **H1** — N = 2 biphoton coincidence microscopy (Ch3) vs classical coherent (Ch1) and classical correlated (Ch2)
  imaging for weak absorptive features. *Primary metric: test-feature absorption RMSE.*
- **H2** — N = 2 quantum phase/DIC (Ch5) vs **classical DIC** (Ch4). *Primary metric: phase-difference RMSE.*
- **H3** — centroid and conditional position selection on the same two-photon records (secondary analysis).
- **H4** — how much of an apparent gain is explained by classical correlations, coincidence filtering or
  reconstruction; entangled vs separable controls.
""")
    st.subheader("Five channels, one shared phantom")
    st.markdown("""
| Channel | Observable | Sample dose per quantum |
|---|---|---|
| Ch1 classical coherent | transmittance T | 1 photon |
| Ch2 classical correlated (pseudo-thermal, ratio/covariance) | T | 1 photon (+ reference, not dose) |
| Ch3 QMC N=2 (both photons / heralded) | T² / T | 2 / 1 photons per pair |
| Ch4 classical DIC | δφ | 1 photon |
| Ch5 quantum phase/DIC (N=2 NOON) | 2δφ | 2 photons per pair |
""")
with c2:
    st.subheader("Validation status")
    f = ROOT / "results" / "reports" / "validation_report.json"
    if f.exists():
        r = json.loads(f.read_text())
        ok = r["failed"] == 0
        (st.success if ok else st.error)(f"{r['passed']} passed · {r['failed']} failed · run {r['when']}")
    else:
        st.warning("Validation suite has not been run yet (Methodology & Validation page).")
    st.subheader("Latest experiments")
    exps = em.list_experiments()
    if exps:
        st.dataframe(pd.DataFrame([dict(id=e["id"], name=e["name"], status=e["status"],
                                         conditions=e.get("n_conditions")) for e in exps[:5]]),
                     hide_index=True, width="stretch")
    else:
        st.info("No experiments yet — see Simulation Experiments.")

st.subheader("Development checklist")
st.markdown("""
| Feature | Status |
|---|---|
| Synthetic phantom (3 scene classes, complex transmission, presets, ROIs) | ✅ complete, validated |
| Ch1 coherent ASM imaging + detector model | ✅ complete, validated |
| Ch2 classical correlated control (ratio + covariance, c = 0 control) | ✅ complete, validated |
| Ch3 biphoton QMC (heralded + both-photon, GSM tilt sums, Schmidt, EPR witness, time tags) | ✅ complete, validated (both-photon marginal: validated approximation ≤ 1.5 %) |
| Ch4 classical DIC / Ch5 N=2 NOON phase with ML estimation, offsets, drift | ✅ complete, validated |
| Centroid & conditional analysis on event records | ✅ complete (reduced 64×64 joint grid, documented) |
| Photon/time accounting tables, infeasibility flags | ✅ complete |
| Monte Carlo engine, bootstrap CIs, Holm, advantage classification | ✅ complete, validated |
| 180-condition core sweep | ✅ runnable & resumable (see Results) |
| Secondary sweeps (λ = 532 nm, NA 0.25/0.65, shear, visibility, window) | 🟡 partial — available interactively; batch runs pending |
| Separation-estimation task (two-disk RMSE) | 🟡 partial — dip-contrast vs separation implemented; full estimator pending |
| Multi-parameter Fisher matrix with nuisance parameters | 🟡 partial — single-parameter Fisher; nuisance A profiled in the estimator |
| ROC curves | ⏳ pending |
""")
info_link("qmc", "ℹ️ What is QMC?")
info_link("photon_loss", "ℹ️ Why η² matters")
