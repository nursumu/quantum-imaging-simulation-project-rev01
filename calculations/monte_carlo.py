"""Monte Carlo engine and statistical inference (Part VIII F-G).

* Reproducible seeds: SeedSequence(seed, spawn_key=(condition, repetition, channel)).
* Paired design: every channel is simulated for the same repetition indices,
  so RMSE ratios are bootstrapped by resampling repetitions jointly.
* 95 % percentile bootstrap CIs (B = 2000) for RMSE and quantum/classical
  RMSE ratios; bootstrap two-sided p-value for ratio = 1.
* Holm step-down correction over the confirmatory family.
* Advantage classification (research convention, not a clinical threshold):
    CI upper < 1   -> quantum advantage ("practical" if upper <= 0.90)
    CI lower > 1   -> classical advantage
    otherwise      -> no statistically established difference
  Confirmatory decisions additionally require Holm-adjusted p < 0.05.
  Phase comparisons where BOTH RMSEs exceed 0.5 x the prior RMSE (uniform on
  |dphi| < pi/2, 0.907 rad) are labelled 'both uninformative': the ratio then
  reflects estimator behaviour at the prior boundary, not information.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from models import (coherent_imaging as ch1, classical_correlation as ch2,
                    biphoton_qmc as ch3, classical_dic as ch4, quantum_phase_dic as ch5)
from models import cell_phantom as cp
from calculations.image_metrics import rmse, cnr, bias

CHANNELS = {
    "ch1": "Ch1 classical coherent",
    "ch2_ratio": "Ch2 classical correlated (ratio)",
    "ch2_cov": "Ch2 classical correlated (covariance)",
    "ch3_both": "Ch3 QMC N=2 (both photons, entangled)",
    "ch3_heralded": "Ch3 QMC heralded",
    "ch3_sep": "Ch3 control: correlated separable",
    "ch4": "Ch4 classical DIC",
    "ch5": "Ch5 quantum phase/DIC N=2",
}
ABS_CHANNELS = ["ch1", "ch2_ratio", "ch2_cov", "ch3_both", "ch3_heralded", "ch3_sep"]
PHASE_CHANNELS = ["ch4", "ch5"]

# (id, quantum, classical, metric, scenes, family)
COMPARISONS = [
    ("H1", "ch3_both", "ch1", "abs_param_err", ("absorption", "mixed"), "confirmatory"),
    ("H2", "ch5", "ch4", "phase_rmse", ("phase", "mixed"), "confirmatory"),
    ("H1b", "ch3_both", "ch2_ratio", "abs_param_err", ("absorption", "mixed"), "exploratory"),
    ("H1c", "ch3_heralded", "ch1", "abs_param_err", ("absorption", "mixed"), "exploratory"),
    ("H1-img", "ch3_both", "ch1", "img_rmse_T", ("absorption", "mixed"), "exploratory"),
    ("H4", "ch3_both", "ch3_sep", "abs_param_err", ("absorption", "mixed"), "exploratory"),
]


def rng_for(seed, cond, rep, ch_idx):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(cond, rep, ch_idx)))


def build_scene_cache(scene, cfg, want_joint=False, keep_joint=False):
    o = cfg.optics
    ph = cp.generate(cp.preset(scene), n=o.grid_n, fov_um=o.fov_um, wavelength_um=o.wavelength_um)
    roi = cp.roi_masks(ph, o.det_bin)
    fields = ch4.dic_fields(ph, cfg)
    p3 = ch3.prepare(ph, cfg, want_joint=want_joint)
    if not keep_joint:
        p3.pop("joint", None)
    return dict(scene=scene, ph=ph, roi=roi, fields=fields, p3=p3)


def _abs_metrics(T_hat, truth_T, roi):
    A_true = 1 - truth_T[roi["test"]].mean()
    v = T_hat[roi["test"]]
    A_hat = 1 - (np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan)
    return dict(img_rmse_T=rmse(T_hat, truth_T, roi["cell"]),
                abs_param_err=float(A_hat - A_true), abs_param_true=float(A_true),
                cnr_test=cnr(1 - T_hat, roi["test"], roi["test_bg"]))


def run_condition(cache, cfg, cond_idx, channels=None, n_mc=None):
    channels = channels or list(CHANNELS)
    n_mc = n_mc or cfg.n_mc
    ph, roi = cache["ph"], cache["roi"]
    p1 = ch1.prepare(ph, cfg)
    p2 = ch2.prepare(ph, cfg, p1)
    p4 = ch4.prepare(ph, cfg, cache["fields"])
    p5 = ch5.prepare(ph, cfg, p4)
    truth_T = p1["truth_T"]
    truth_dphi = cache["fields"]["truth_dphi"]
    rows, accts = [], {}
    for rep in range(n_mc):
        for ci, ch in enumerate(channels):
            rng = rng_for(cfg.seed, cond_idx, rep, ci)
            t0 = time.perf_counter()
            if ch == "ch1":
                r = ch1.acquire(p1, ph, cfg, rng); m = _abs_metrics(r["T_hat"], truth_T, roi)
            elif ch in ("ch2_ratio", "ch2_cov"):
                if ch == "ch2_cov" and cfg.corr_contrast == 0:
                    continue
                r = ch2.acquire(p2, ph, cfg, rng)
                est = r["T_ratio"] if ch == "ch2_ratio" else r["T_cov"]
                m = _abs_metrics(est, truth_T, roi)
            elif ch == "ch3_both":
                r = ch3.acquire(cache["p3"], ph, cfg, rng, mode="both"); m = _abs_metrics(r["T_hat"], truth_T, roi)
            elif ch == "ch3_heralded":
                r = ch3.acquire(cache["p3"], ph, cfg, rng, mode="heralded"); m = _abs_metrics(r["T_hat"], truth_T, roi)
            elif ch == "ch3_sep":
                r = ch3.acquire(cache["p3"], ph, cfg, rng, mode="both", variant="separable")
                m = _abs_metrics(r["T_hat"], truth_T, roi)
            elif ch == "ch4":
                r = ch4.acquire(p4, ph, cfg, rng, roi=roi["cell"])
                m = dict(phase_rmse=rmse(r["dphi_hat"], truth_dphi, roi["cell"]),
                         phase_bias=bias(r["dphi_hat"], truth_dphi, roi["cell"]))
            elif ch == "ch5":
                r = ch5.acquire(p5, ph, cfg, rng, roi=roi["cell"])
                m = dict(phase_rmse=rmse(r["dphi_hat"], truth_dphi, roi["cell"]),
                         phase_bias=bias(r["dphi_hat"], truth_dphi, roi["cell"]))
            else:
                continue
            a = r["accounting"]
            a.wall_clock_s = time.perf_counter() - t0
            if rep == 0:
                accts[ch] = a
            rows.append(dict(cond=cond_idx, rep=rep, channel=ch, feasible=a.feasible, **m))
    return pd.DataFrame(rows), accts


# ---------------------------------------------------------------- statistics
def rmse_of(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.nanmean(x**2)))


def channel_metric(df, ch, metric):
    """Per-repetition contributions whose RMS is the condition RMSE."""
    d = df[df.channel == ch].sort_values("rep")
    return d[metric].to_numpy(float)


def bootstrap_rmse_ci(x, B=2000, rng=None, alpha=0.05):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, (B, x.size))
    bs = np.sqrt(np.nanmean(x[idx] ** 2, axis=1))
    return rmse_of(x), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_ratio(xq, xc, B=2000, rng=None, alpha=0.05):
    rng = rng or np.random.default_rng(1)
    xq, xc = np.asarray(xq, float), np.asarray(xc, float)
    n = min(xq.size, xc.size)
    xq, xc = xq[:n], xc[:n]
    idx = rng.integers(0, n, (B, n))
    rq = np.sqrt(np.nanmean(xq[idx] ** 2, 1))
    rc = np.sqrt(np.nanmean(xc[idx] ** 2, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = rq / rc
    est = rmse_of(xq) / rmse_of(xc)
    lo, hi = np.nanquantile(rb, alpha / 2), np.nanquantile(rb, 1 - alpha / 2)
    # two-sided p-value for log(ratio) = 0 from the bootstrap standard error of
    # log(ratio) (normal approximation). A pure bootstrap tail count cannot go
    # below 1/B, which would make Holm over ~240 tests impossible to pass.
    from scipy.stats import norm
    lr = np.log(rb[np.isfinite(rb) & (rb > 0)])
    se = float(np.std(lr, ddof=1)) if lr.size > 2 else np.inf
    p = float(2 * norm.sf(abs(np.log(est)) / se)) if se > 0 and np.isfinite(se) and est > 0 else 1.0
    return float(est), float(lo), float(hi), min(p, 1.0)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


PHASE_PRIOR_RMSE = np.pi / np.sqrt(12)   # uniform draw on (-pi/2, pi/2): ~0.907 rad
UNINFORMATIVE_FRACTION = 0.5            # research convention (documented)


def classify(lo, hi, feasible=True, holm_sig=None, uninformative=False):
    if not feasible:
        return "infeasible"
    if uninformative:
        return "both uninformative"
    if hi < 1:
        lab = "quantum advantage (practical)" if hi <= 0.90 else "quantum advantage"
    elif lo > 1:
        lab = "classical advantage"
    else:
        return "no established difference"
    if holm_sig is False:
        return "not significant after Holm"
    return lab


def summarise(raw: pd.DataFrame, conditions: pd.DataFrame) -> pd.DataFrame:
    """One row per (condition, comparison) with ratio CI, p, Holm and class."""
    out = []
    for _, c in conditions.iterrows():
        d = raw[raw.cond == c.cond]
        for cid, q, k, metric, scenes, fam in COMPARISONS:
            if c.scene not in scenes:
                continue
            xq, xc = channel_metric(d, q, metric), channel_metric(d, k, metric)
            if xq.size == 0 or xc.size == 0:
                continue
            est, lo, hi, p = paired_ratio(xq, xc)
            rq = bootstrap_rmse_ci(xq)
            rc = bootstrap_rmse_ci(xc)
            feas = bool(d[d.channel.isin([q, k])].feasible.all())
            out.append(dict(cond=c.cond, scene=c.scene, dose=c.dose, eta=c.eta, bg=c.bg,
                            comparison=cid, quantum=q, classical=k, metric=metric, family=fam,
                            rmse_q=rq[0], rmse_q_lo=rq[1], rmse_q_hi=rq[2],
                            rmse_c=rc[0], rmse_c_lo=rc[1], rmse_c_hi=rc[2],
                            ratio=est, ratio_lo=lo, ratio_hi=hi, p=p, n=int(xq.size),
                            feasible=feas))
    s = pd.DataFrame(out)
    if s.empty:
        return s
    s["p_holm"] = np.nan
    conf = s.family == "confirmatory"
    if conf.any():
        s.loc[conf, "p_holm"] = holm(s.loc[conf, "p"].to_numpy())
    thr = UNINFORMATIVE_FRACTION * PHASE_PRIOR_RMSE
    s["uninformative"] = (s.metric == "phase_rmse") & (s.rmse_q > thr) & (s.rmse_c > thr)
    s["class"] = [classify(r.ratio_lo, r.ratio_hi, r.feasible,
                           (r.p_holm < 0.05) if r.family == "confirmatory" else None, bool(r.uninformative))
                  for r in s.itertuples()]
    return s


def channel_table(raw: pd.DataFrame, conditions: pd.DataFrame) -> pd.DataFrame:
    """RMSE (+95 % CI) of every channel and metric per condition."""
    out = []
    for _, c in conditions.iterrows():
        d = raw[raw.cond == c.cond]
        for ch in d.channel.unique():
            dd = d[d.channel == ch]
            for metric in ("abs_param_err", "img_rmse_T", "phase_rmse"):
                if metric in dd and dd[metric].notna().any():
                    r, lo, hi = bootstrap_rmse_ci(dd[metric].to_numpy(float))
                    out.append(dict(cond=c.cond, scene=c.scene, dose=c.dose, eta=c.eta, bg=c.bg,
                                    channel=ch, metric=metric, rmse=r, lo=lo, hi=hi, n=len(dd),
                                    mean_cnr=float(dd["cnr_test"].mean()) if "cnr_test" in dd else np.nan))
    return pd.DataFrame(out)
