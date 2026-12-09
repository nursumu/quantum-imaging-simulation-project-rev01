import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from calculations.monte_carlo import CHANNELS, COMPARISONS
from calculations import fisher_information as fi
from experiments import experiment_manager as em
from utils.visualization import show, CLASS_COLORS, CLASS_ORDER, explain
from utils import session_state as ss

st.title("📊 Comparative Analysis Dashboard")
st.caption("All comparisons: equal incident sample photon dose, equal acquisition time (10 s), compatible observables. "
           "Ratios are RMSE_quantum / RMSE_classical with 95 % paired-bootstrap CIs; confirmatory tests Holm-corrected.")

exps = [e for e in em.list_experiments() if (em.path(e["id"]) / "summary.csv").exists()]
if not exps:
    st.warning("No analysed experiment found. Run the core sweep (Simulation Experiments page or "
               "`python -m experiments.parameter_sweeps`).")
    st.stop()
eid = st.selectbox("Experiment", [e["id"] for e in exps],
                   format_func=lambda i: next(f"{e['name']} · {e['id']} · {e['status']}" for e in exps if e["id"] == i))
S = em.load_table(eid, "summary")
CH = em.load_table(eid, "channels")
ACC = em.load_table(eid, "accounting")
cfg_e = em.load_config(eid)
n_mc = int(S.n.max())

tab = st.tabs(["Advantage maps", "Dose / efficiency / background", "Fisher & phase", "Time, loss & accidentals",
               "Resolution vs separation", "Tables"])

# ------------------------------------------------------------------ advantage maps
with tab[0]:
    c = st.columns(3)
    comp = c[0].selectbox("Comparison", S.comparison.unique().tolist(),
                          format_func=lambda k: next(f"{k}: {CHANNELS[q]} vs {CHANNELS[cl]} [{m}] ({fam})"
                                                     for (i, q, cl, m, _, fam) in COMPARISONS if i == k))
    s = S[S.comparison == comp]
    scene = c[1].selectbox("Scene", s.scene.unique().tolist())
    dose = c[2].selectbox("Photon dose", sorted(s.dose.unique()), index=len(s.dose.unique()) - 1,
                          format_func=lambda d: f"{d:.0e}")
    d = s[(s.scene == scene) & (s.dose == dose)]
    etas, bgs = sorted(d.eta.unique()), sorted(d.bg.unique())
    code = {k: i for i, k in enumerate(CLASS_ORDER)}
    Z = np.full((len(bgs), len(etas)), np.nan)
    txt = np.empty((len(bgs), len(etas)), dtype=object)
    for _, r in d.iterrows():
        i, j = bgs.index(r.bg), etas.index(r.eta)
        Z[i, j] = code[r["class"]]
        txt[i, j] = f"{r.ratio:.2f}<br>[{r.ratio_lo:.2f}, {r.ratio_hi:.2f}]"
    ncls = len(CLASS_ORDER)
    scale = []
    for k, col in enumerate(CLASS_COLORS.values()):
        scale += [[k / ncls, col], [(k + 1) / ncls, col]]
    fig = go.Figure(go.Heatmap(z=Z, x=[str(e) for e in etas], y=[str(b) for b in bgs], text=txt,
                               texttemplate="%{text}", zmin=0, zmax=ncls, colorscale=scale, showscale=False,
                               hovertemplate="η=%{x}, B/S=%{y}<br>ratio %{text}<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    fig.update_layout(height=420, xaxis_title="total arm efficiency η", yaxis_title="background / signal ratio",
                      title=f"{comp}: RMSE ratio [95 % CI], scene={scene}, dose={dose:.0e}, n = {n_mc} reps/condition")
    show(fig)
    st.markdown(" ".join(f"<span style='background:{col};padding:2px 6px;border-radius:3px;color:"
                         f"{'white' if k in ('quantum advantage (practical)', 'classical advantage', 'infeasible') else 'black'}'>{k}</span>"
                         for k, col in CLASS_COLORS.items()), unsafe_allow_html=True)
    st.markdown("#### Overview of all conditions for this comparison")
    ov = s.groupby(["scene", "dose", "class"]).size().unstack(fill_value=0)
    st.dataframe(ov, width="stretch")

# ------------------------------------------------------------------ RMSE charts
with tab[1]:
    c = st.columns(4)
    metric = c[0].selectbox("Metric", ["abs_param_err", "img_rmse_T", "phase_rmse"],
                            format_func=lambda m: {"abs_param_err": "test-feature absorption RMSE",
                                                   "img_rmse_T": "T image RMSE", "phase_rmse": "phase RMSE (rad)"}[m])
    sc = c[1].selectbox("Scene ", CH.scene.unique().tolist(), index=CH.scene.unique().tolist().index("mixed") if "mixed" in CH.scene.unique() else 0)
    eta0 = c[2].selectbox("η (for dose/background plots)", sorted(CH.eta.unique()), index=3 if len(CH.eta.unique()) > 3 else 0)
    bg0 = c[3].selectbox("B/S (for dose/efficiency plots)", sorted(CH.bg.unique()), index=1 if len(CH.bg.unique()) > 1 else 0)
    chans = [k for k in CH[CH.metric == metric].channel.unique()]
    sel = st.multiselect("Channels", chans, default=[k for k in chans if k != "ch2_cov"], format_func=lambda k: CHANNELS.get(k, k))
    dose0 = st.select_slider("Dose (for efficiency/background plots)", sorted(CH.dose.unique()), value=sorted(CH.dose.unique())[-1],
                             format_func=lambda v: f"{v:.0e}")

    def plot_vs(x, fixed, logx, title, ycol="rmse", ylab=None):
        dd = CH[(CH.metric == metric) & (CH.scene == sc)]
        for k, v in fixed.items():
            dd = dd[dd[k] == v]
        fig = go.Figure()
        for chn in sel:
            e = dd[dd.channel == chn].sort_values(x)
            if ycol == "rmse":
                fig.add_trace(go.Scatter(x=e[x], y=e.rmse, name=CHANNELS[chn], mode="lines+markers",
                                         error_y=dict(type="data", symmetric=False, array=e.hi - e.rmse, arrayminus=e.rmse - e.lo)))
            else:
                fig.add_trace(go.Scatter(x=e[x], y=e[ycol], name=CHANNELS[chn], mode="lines+markers"))
        fig.update_layout(height=360, title=title + f" · n = {n_mc} reps, 95 % CI",
                          xaxis_title={"dose": "sample photon dose", "eta": "η", "bg": "background / signal"}[x],
                          yaxis_title=ylab or "RMSE", yaxis_type="log")
        if logx:
            fig.update_xaxes(type="log")
        show(fig)

    plot_vs("dose", dict(eta=eta0, bg=bg0), True, f"(1) Photon dose vs RMSE — η={eta0}, B/S={bg0}, equal time")
    plot_vs("eta", dict(dose=dose0, bg=bg0), False, f"(2) Detection efficiency vs RMSE — dose={dose0:.0e}, B/S={bg0}")
    plot_vs("bg", dict(dose=dose0, eta=eta0), False, f"(2b) Background vs RMSE — dose={dose0:.0e}, η={eta0}")
    if metric != "phase_rmse":
        plot_vs("bg", dict(dose=dose0, eta=eta0), False, f"(3) Background vs CNR (test feature) — dose={dose0:.0e}, η={eta0}",
                ycol="mean_cnr", ylab="mean CNR")

# ------------------------------------------------------------------ Fisher & phase
with tab[2]:
    c = st.columns(3)
    eta_f = c[0].slider("η", 0.1, 1.0, 0.7, 0.05)
    Vq = c[1].slider("V quantum", 0.7, 1.0, cfg_e.noise.visibility_quantum, 0.01)
    Vc = c[2].slider("V classical", 0.7, 1.0, cfg_e.noise.visibility_classical, 0.01)
    doses = np.logspace(3, 8, 30)
    Fc = fi.analytic_classical_dic(0.0, np.pi / 2, Vc, eta_f) * doses
    Fq = fi.analytic_noon2_per_pair(0.0, np.pi / 2, Vq, eta_f) / 2 * doses
    Fa_c = fi.fisher_absorption_classical(0.1, eta_f) * doses
    Fa_q = fi.fisher_absorption_n2(0.1, eta_f) * doses
    fig = go.Figure([go.Scatter(x=doses, y=Fc, name="classical DIC (phase)"), go.Scatter(x=doses, y=Fq, name="N=2 NOON (phase)"),
                     go.Scatter(x=doses, y=Fa_c, name="classical (absorption A=0.1)", line=dict(dash="dot")),
                     go.Scatter(x=doses, y=Fa_q, name="N=2 both photons (absorption, σ_c→0)", line=dict(dash="dot"))])
    fig.update_layout(height=360, xaxis_type="log", yaxis_type="log", xaxis_title="photons on the sample (per pixel)",
                      yaxis_title="Fisher information", title="(4) Photon dose vs Fisher information — analytic, background-free")
    show(fig)
    dphi = np.linspace(-np.pi / 2 + 0.01, np.pi / 2 - 0.01, 200)
    nph = 100
    crb_c = 1 / np.sqrt(nph * np.mean([fi.analytic_classical_dic(dphi, t, Vc, eta_f) for t in cfg_e.phase_offsets], 0))
    crb_q = 1 / np.sqrt(nph / 2 * np.mean([fi.analytic_noon2_per_pair(dphi, t, Vq, eta_f) for t in cfg_e.phase_offsets], 0))
    fig = go.Figure([go.Scatter(x=dphi, y=crb_c, name="classical DIC"), go.Scatter(x=dphi, y=crb_q, name="N=2 NOON")])
    fig.update_layout(height=340, xaxis_title="phase difference δφ (rad)", yaxis_title="CRB σ(δφ) (rad)",
                      title=f"(6) Phase difference vs phase-estimation bound — {nph} photons/pixel, 4-step offsets, η={eta_f}")
    show(fig)
    V = np.linspace(0.7, 0.999, 60)
    fig = go.Figure([go.Scatter(x=V, y=fi.analytic_noon2_per_pair(0, np.pi / 2, V, eta_f) / 2, name="N=2 per photon"),
                     go.Scatter(x=V, y=fi.analytic_classical_dic(0, np.pi / 2, V, eta_f), name="classical per photon")])
    fig.update_layout(height=320, xaxis_title="visibility V", yaxis_title="Fisher information per photon",
                      title=f"(7) Visibility vs Fisher information at the operating point (η={eta_f})")
    show(fig)

# ------------------------------------------------------------------ time, loss, accidentals
with tab[3]:
    eta = np.linspace(0, 1, 101)
    rng = np.random.default_rng(0)
    eta_mc = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    mc = [np.mean((rng.random(20000) < e) & (rng.random(20000) < e)) for e in eta_mc]
    fig = go.Figure([go.Scatter(x=eta, y=eta**2, name="analytic η²"),
                     go.Scatter(x=eta_mc, y=mc, mode="markers", name="Monte Carlo (20 000 pairs)")])
    fig.update_layout(height=320, xaxis_title="arm efficiency η", yaxis_title="P(both photons detected)",
                      title="(8) Loss vs coincidence probability")
    show(fig)
    if not ACC.empty and "accidental_coincidences" in ACC:
        a = ACC[ACC.channel_key == "ch3_both"].merge(em.load_table(eid, "conditions"), on="cond")
        a = a[a.true_coincidences > 0]
        a["acc_ratio"] = a.accidental_coincidences / a.true_coincidences
        fig = go.Figure([go.Scatter(x=g.bg, y=g.acc_ratio, mode="markers+lines", name=f"dose {k[0]:.0e}, η {k[1]}")
                         for k, g in a[a.scene == "mixed"].groupby(["dose", "eta"]) if k[1] in (0.3, 0.9)])
        fig.update_layout(height=340, xaxis_title="background / signal", yaxis_title="accidental / true coincidences",
                          yaxis_type="log", title="(9) Background vs accidental-coincidence ratio (Ch3 both, mixed scene; from sweep accounting)")
        show(fig)
    st.markdown("#### (5) Acquisition time vs estimation error at equal dose (live Monte Carlo)")
    st.caption("At equal dose, time enters through dark counts (rate × T) and accidentals (∝ R_s R_i Δt T = S_s S_i Δt / T).")
    if st.button("Run time sweep (≈20 s)"):
        from calculations import monte_carlo as mcm
        cfg0 = ss.get_cfg().with_(scene="mixed", dose=1e6, noise_eta=0.7, noise_bg_ratio=0.1, noise_dark_rate=100.0, n_mc=20)
        cache = mcm.build_scene_cache("mixed", cfg0)
        rows = []
        for T in (0.01, 0.1, 1.0, 10.0, 100.0):
            raw, _ = mcm.run_condition(cache, cfg0.with_(acq_time_s=T), 0, channels=["ch1", "ch3_both", "ch4", "ch5"], n_mc=20)
            for chn, g in raw.groupby("channel"):
                col = "phase_rmse" if chn in ("ch4", "ch5") else "abs_param_err"
                rows.append(dict(T=T, channel=CHANNELS[chn], rmse=float(np.sqrt(np.mean(g[col] ** 2)))))
        df = pd.DataFrame(rows)
        fig = go.Figure([go.Scatter(x=g["T"], y=g.rmse, name=k, mode="lines+markers") for k, g in df.groupby("channel")])
        fig.update_layout(height=340, xaxis_type="log", yaxis_type="log", xaxis_title="acquisition time (s)",
                          yaxis_title="RMSE", title="Error vs acquisition time, dose 1e6, η 0.7, B/S 0.1, dark 100/s, n=20")
        show(fig)

# ------------------------------------------------------------------ resolution
with tab[4]:
    st.caption("(10) Noise-free two-disk target: dip visibility between the disks, (I_peak − I_mid)/(I_peak + I_mid) of the "
               "absorption profile, as a function of centre-to-centre separation (disk diameter 1 µm).")
    if st.button("Compute separation sweep (≈30 s)"):
        from models import cell_phantom as cp, coherent_imaging as ch1
        from quantum.joint_probability import gsm_marginal, both_marginal, separable_marginal
        from quantum.biphoton_state import BiphotonParams
        cfg0 = ss.get_cfg()
        p = BiphotonParams(cfg0.biphoton_pump_um, cfg0.biphoton_sigma_um)
        rows = []
        for sep in (1.2, 1.6, 2.0, 2.5, 3.0):
            ph = cp.generate(cp.preset("absorption", test_separation_um=sep, test_disk_diam_um=1.0, a_test=0.2,
                                       test_centre_um=(3.0, -7.0), organelles=()), n=256)
            n = ph["n"]
            row = ph["Y"][:, 0]
            iy = int(np.argmin(np.abs(row + 7.0)))
            xs = ph["X"][iy] - 3.0
            prof = {}
            prof["Ch1 coherent"] = 1 - ch1.prepare(ph, cfg0)["I"][iy]
            M0, _ = gsm_marginal(np.ones_like(ph["t"]), 51.2, 0.81, cfg0.optics.na, p)
            prof["Ch3 heralded"] = 1 - (gsm_marginal(ph["t"], 51.2, 0.81, cfg0.optics.na, p)[0] / M0)[iy]
            prof["Ch3 both (√)"] = 1 - np.sqrt(both_marginal(ph["t"], 51.2, 0.81, cfg0.optics.na, p)[0] / M0)[iy]
            S0 = separable_marginal(np.ones_like(ph["T"]), 51.2, 0.81, cfg0.optics.na, p)
            prof["Ch3 separable (√)"] = 1 - np.sqrt(separable_marginal(ph["T"], 51.2, 0.81, cfg0.optics.na, p) / S0)[iy]
            for k, v in prof.items():
                mid = v[np.argmin(np.abs(xs))]
                pk = v[np.argmin(np.abs(xs - sep / 2))]
                rows.append(dict(sep=sep, channel=k, dip=(pk - mid) / (pk + mid + 1e-12)))
        df = pd.DataFrame(rows)
        fig = go.Figure([go.Scatter(x=g.sep, y=g.dip, name=k, mode="lines+markers") for k, g in df.groupby("channel")])
        fig.update_layout(height=360, xaxis_title="feature separation (µm)", yaxis_title="dip visibility",
                          title="(10) Feature separation vs resolution performance (noise-free, NA 0.4, 810 nm)")
        show(fig)

with tab[5]:
    st.dataframe(S, width="stretch", hide_index=True)

explain(["rmse", "confidence_interval", "significance", "fisher"], ["rmse", "crb"])
