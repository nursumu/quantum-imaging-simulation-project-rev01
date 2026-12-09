"""Export: CSV, JSON, publication PNG figures and the scientific summary report."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calculations.monte_carlo import CHANNELS

LABEL = {"abs_param_err": "Test-feature absorption RMSE", "img_rmse_T": "Transmittance image RMSE (cell ROI)",
         "phase_rmse": "Phase-difference RMSE (rad)"}


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def json_bytes(obj) -> bytes:
    return json.dumps(obj, indent=2, default=str).encode()


def fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def figure_rmse_vs(ch: pd.DataFrame, x: str, metric: str, fixed: dict, channels, n_mc: int, title_extra=""):
    """Publication figure: RMSE (95 % CI) vs a sweep variable, with conditions & n."""
    d = ch[(ch.metric == metric)]
    for k, v in fixed.items():
        d = d[d[k] == v]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for c in channels:
        e = d[d.channel == c].sort_values(x)
        if e.empty:
            continue
        ax.errorbar(e[x], e.rmse, yerr=[e.rmse - e.lo, e.hi - e.rmse], marker="o", ms=4, capsize=3,
                    label=CHANNELS.get(c, c))
    xl = {"dose": "Sample photon dose (photons)", "eta": "Total arm efficiency η",
          "bg": "Background / signal ratio"}[x]
    ax.set_xlabel(xl)
    ax.set_ylabel(LABEL.get(metric, metric))
    if x in ("dose",):
        ax.set_xscale("log")
    if x == "bg":
        ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("log")
    cond = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in fixed.items())
    ax.set_title(f"{cond}; n = {n_mc} MC reps; 95 % bootstrap CI {title_extra}", fontsize=7.5)
    ax.legend(fontsize=6.5, frameon=False)
    ax.grid(alpha=0.3, which="both")
    return fig


def report_markdown(meta: dict, cfg: dict, summary: pd.DataFrame, validation: dict) -> str:
    lines = [f"# Scientific summary report — {meta.get('name', '')}",
             "", f"Experiment ID: `{meta.get('id')}`  ", f"Created: {meta.get('created')}  ",
             f"Code: {meta.get('environment', {}).get('code_version')} (git {meta.get('environment', {}).get('git')})  ",
             f"Validation suite: {validation.get('passed')} passed, {validation.get('failed')} failed "
             f"({validation.get('when')})", "",
             "**All results are computational (synthetic phantoms); no biological or clinical claim is made.**", "",
             "## Fixed settings", "",
             f"λ = {cfg['optics']['wavelength_um'] * 1e3:.0f} nm, NA = {cfg['optics']['na']}, "
             f"T_acq = {cfg['acq_time_s']} s, n_MC = {cfg['n_mc']}, seed = {cfg['seed']}, "
             f"biphoton σ_c = {cfg['biphoton_sigma_um']} µm, σ_p = {cfg['biphoton_pump_um']} µm, "
             f"V_classical = {cfg['noise']['visibility_classical']}, V_quantum = {cfg['noise']['visibility_quantum']}.", ""]
    if summary.empty:
        lines.append("_No summary available yet._")
        return "\n".join(lines)
    lines += ["## Outcome counts per comparison", ""]
    tab = summary.groupby(["comparison", "family", "class"]).size().unstack(fill_value=0)
    lines.append(tab.to_markdown())
    lines += ["", "Classification: ratio = RMSE_quantum / RMSE_classical; 95 % paired bootstrap CI; "
              "confirmatory comparisons Holm-corrected; 'practical' = upper CI ≤ 0.90 (research convention).", ""]
    for cid in summary.comparison.unique():
        s = summary[summary.comparison == cid]
        best = s.sort_values("ratio").iloc[0]
        worst = s.sort_values("ratio").iloc[-1]
        lines += [f"### {cid}: {CHANNELS.get(best.quantum)} vs {CHANNELS.get(best.classical)} ({best.metric})",
                  f"- conditions analysed: {len(s)}",
                  f"- lowest ratio {best.ratio:.3f} [{best.ratio_lo:.3f}, {best.ratio_hi:.3f}] at "
                  f"scene={best.scene}, dose={best.dose:g}, η={best.eta}, B/S={best.bg}",
                  f"- highest ratio {worst.ratio:.3f} [{worst.ratio_lo:.3f}, {worst.ratio_hi:.3f}] at "
                  f"scene={worst.scene}, dose={worst.dose:g}, η={worst.eta}, B/S={worst.bg}", ""]
    lines += ["## Limitations", "",
              "- Thin-sample scalar optics, aberration-free pupil; phantoms are synthetic.",
              "- Calibration maps assumed noise-free; detectors linear (no dead time).",
              "- Both-photon QMC marginal uses a validated slowly-varying approximation (≤1.5 % vs exact 4-D).",
              "- N=2 phase channel assumes pixel-local two-photon detection with number-resolving parity readout."]
    return "\n".join(lines)
