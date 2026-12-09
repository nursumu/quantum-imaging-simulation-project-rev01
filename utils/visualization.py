"""Plot helpers (Plotly for the UI, Matplotlib for publication PNG export)
and cross-links to the Scientific Knowledge Center."""
from __future__ import annotations

import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st

KNOWLEDGE_PAGE = "pages/10_scientific_knowledge.py"
FORMULA_PAGE = "pages/11_formula_explorer.py"

CLASS_COLORS = {
    "quantum advantage (practical)": "#1a7f37",
    "quantum advantage": "#7cc38a",
    "no established difference": "#bdbdbd",
    "not significant after Holm": "#e0e0e0",
    "both uninformative": "#f3e5ab",
    "classical advantage": "#c0392b",
    "infeasible": "#222222",
}
CLASS_ORDER = list(CLASS_COLORS)


def image(a, title, fov=51.2, unit="", cmap="Viridis", zmin=None, zmax=None, height=330):
    n = a.shape[0]
    x = (np.arange(n) - n / 2 + 0.5) * fov / n
    fig = go.Figure(go.Heatmap(z=a, x=x, y=x, colorscale=cmap, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=unit, thickness=12)))
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=height,
                      margin=dict(l=10, r=10, t=35, b=10),
                      xaxis=dict(title="x (µm)", scaleanchor="y", constrain="domain"),
                      yaxis=dict(title="y (µm)", constrain="domain"))
    return fig


def show(fig, **kw):
    st.plotly_chart(fig, width="stretch", **kw)


def info_link(key, label=None, kind="term"):
    """Cross-page scientific link (ℹ️) to the Knowledge Center or Formula Explorer."""
    if kind == "formula":
        st.page_link(FORMULA_PAGE, label=label or f"ℹ️ formula: {key}", query_params={"formula": key})
    else:
        st.page_link(KNOWLEDGE_PAGE, label=label or f"ℹ️ {key}", query_params={"term": key})


def explain(term_keys=(), formula_keys=(), title="ℹ️ Scientific background"):
    """Expandable inline explanation + direct navigation links."""
    from knowledge.glossary import BY_KEY as G
    from knowledge.formulas import BY_KEY as F
    with st.expander(title):
        for k in formula_keys:
            f = F.get(k)
            if f:
                st.markdown(f"**{f['name']}**")
                st.latex(f["latex"])
                st.caption("; ".join(f"{s}: {m} [{u}]" for s, m, u in f["variables"]))
                st.caption(f"Assumptions: {f['assumptions']} Limitations: {f['limitations']}")
                info_link(k, f"→ open in Formula Explorer: {f['name']}", "formula")
        for k in term_keys:
            g = G.get(k)
            if g:
                st.markdown(f"**{g['en']}** — *{g['tr_name']}*: {g['tr']}")
                info_link(k, f"→ Knowledge Center: {g['en']}")


def accounting_table(acct, wavelength_um=0.81):
    import pandas as pd
    rows = acct.table(wavelength_um)
    df = pd.DataFrame(rows, columns=["Quantity", "Value"])
    df["Value"] = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in df["Value"]]
    st.dataframe(df, hide_index=True, width="stretch")
    for n in acct.notes:
        st.caption("⚠️ " + n)


def mpl_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()
