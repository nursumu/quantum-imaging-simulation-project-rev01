import json

import pandas as pd
import streamlit as st

from config import ExperimentConfig, SWEEP_SCENES, SWEEP_DOSES, SWEEP_ETAS, SWEEP_BGS
from calculations.monte_carlo import CHANNELS
from experiments import experiment_manager as em
from experiments import parameter_sweeps as ps

st.title("🧪 Simulation Experiment Manager")
st.caption("Create, run (resumably, in chunks), save, reopen and compare experiments. Every experiment has a unique ID "
           "and stores date/time, code version (git), configuration, seed, channels, photon accounting, "
           "acquisition time, statistical results and the validation status at creation.")

t = st.tabs(["Create", "Run / resume", "Compare versions"])
with t[0]:
    name = st.text_input("Experiment name", "Custom sweep")
    c = st.columns(4)
    scenes = c[0].multiselect("Scenes", SWEEP_SCENES, default=list(SWEEP_SCENES))
    doses = c[1].multiselect("Doses", SWEEP_DOSES, default=list(SWEEP_DOSES), format_func=lambda d: f"{d:.0e}")
    etas = c[2].multiselect("Efficiencies η", SWEEP_ETAS, default=list(SWEEP_ETAS))
    bgs = c[3].multiselect("Background ratios", SWEEP_BGS, default=list(SWEEP_BGS))
    c = st.columns(4)
    n_mc = c[0].number_input("Monte Carlo repetitions", 5, 1000, 100)
    seed = c[1].number_input("Random seed", 0, 2**31 - 1, 12345)
    sc = c[2].selectbox("Biphoton σ_c (µm)", [0.5, 0.75, 1.0, 1.5, 2.0], index=2)
    win = c[3].selectbox("Coincidence window (ns)", [0.1, 0.3, 1.0, 3.0, 10.0], index=2)
    c = st.columns(4)
    vq = c[0].slider("V quantum", 0.7, 1.0, 0.90, 0.01)
    vc = c[1].slider("V classical", 0.7, 1.0, 0.98, 0.01)
    lam = c[2].selectbox("Wavelength (nm)", [810, 532])
    na = c[3].selectbox("NA", [0.40, 0.25, 0.65])
    chans = st.multiselect("Channels", list(CHANNELS), default=list(CHANNELS), format_func=lambda k: CHANNELS[k])
    conds = ps.core_conditions(scenes, doses, etas, bgs)
    st.caption(f"{len(conds)} conditions × {n_mc} repetitions × {len(chans)} channel branches "
               f"= {len(conds) * n_mc * len(chans):,} analysis outputs (upper bound).")
    if lam != 810 or na != 0.40:
        st.info("Secondary sweep: wavelength / NA differ from the fixed main-block settings (810 nm, NA 0.40).")
    if st.button("Create experiment", type="primary", disabled=len(conds) == 0):
        cfg = ExperimentConfig(n_mc=int(n_mc), seed=int(seed), biphoton_sigma_um=float(sc)).with_(
            noise_coinc_window_ns=float(win), noise_visibility_quantum=float(vq), noise_visibility_classical=float(vc),
            optics_wavelength_um=lam / 1000, optics_na=float(na))
        eid = em.create(name, cfg, conds, channels=chans)
        st.success(f"Created {eid}")

with t[1]:
    exps = em.list_experiments()
    if not exps:
        st.info("No experiments yet.")
    else:
        eid = st.selectbox("Experiment", [e["id"] for e in exps],
                           format_func=lambda i: next(f"{e['name']} · {i} · {e['status']}" for e in exps if e["id"] == i))
        meta = em.load_meta(eid)
        raw = em.load_table(eid, "raw_reps")
        done = raw.cond.nunique() if not raw.empty else 0
        st.progress(done / meta["n_conditions"], text=f"{done}/{meta['n_conditions']} conditions completed "
                                                       f"(incremental saving: interrupted runs resume here)")
        k = st.number_input("Conditions to run in this chunk", 1, 180, 6)
        st.caption("Long batches run in chunks so they can be paused and resumed; the command line "
                   "`python -m experiments.parameter_sweeps --resume <ID>` runs the remainder unattended.")
        if st.button("Run next chunk", type="primary", disabled=done >= meta["n_conditions"]):
            bar = st.progress(0.0)
            res = ps.run(eid, progress=lambda a, b, el: bar.progress(a / b, text=f"{a}/{b} · {el:.0f} s"), max_new=int(k))
            ps.finalise(eid)
            st.success(f"Chunk finished ({res}). Summary rebuilt.")
        if st.button("Rebuild statistics (summary / CIs / Holm)"):
            ps.finalise(eid)
            st.success("Rebuilt.")
        with st.expander("Metadata"):
            st.json(meta)
        with st.expander("Configuration"):
            st.json(json.loads((em.path(eid) / "config.json").read_text()))

with t[2]:
    exps = em.list_experiments()
    if len(exps) >= 2:
        ids = [e["id"] for e in exps]
        a = st.selectbox("Version A", ids, index=0)
        b = st.selectbox("Version B", ids, index=1)
        ca = json.loads((em.path(a) / "config.json").read_text())
        cb = json.loads((em.path(b) / "config.json").read_text())

        def flat(d, p=""):
            out = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    out.update(flat(v, p + k + "."))
                else:
                    out[p + k] = v
            return out
        fa, fb = flat(ca), flat(cb)
        diff = [dict(parameter=k, A=fa.get(k), B=fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
        st.markdown("**Configuration differences**")
        st.dataframe(pd.DataFrame(diff) if diff else pd.DataFrame([dict(note="identical configuration")]), hide_index=True)
        sa, sb = em.load_table(a, "summary"), em.load_table(b, "summary")
        if not sa.empty and not sb.empty:
            m = sa.merge(sb, on=["scene", "dose", "eta", "bg", "comparison"], suffixes=("_A", "_B"))
            st.dataframe(m[["comparison", "scene", "dose", "eta", "bg", "ratio_A", "ratio_B", "class_A", "class_B"]],
                         hide_index=True, width="stretch")
    else:
        st.info("Need at least two experiments.")
