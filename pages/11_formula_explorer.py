import numpy as np
import plotly.graph_objects as go
import streamlit as st

from knowledge.formulas import FORMULAS, CATEGORIES, BY_KEY
from knowledge.glossary import BY_KEY as G
from utils.visualization import show

st.title("🧮 Mathematical Formula Library & Interactive Explorer")
st.caption("Every calculator calls the same implementation that the simulator uses (module shown under "
           "'Application in the simulator') — no separate copies of the maths.")

qp = st.query_params.get("formula")
c = st.columns([1, 2])
q = c[0].text_input("Search formulas", "")
cat = c[0].selectbox("Category", ["All"] + CATEGORIES)
opts = [f for f in FORMULAS if (cat == "All" or f["category"] == cat) and q.lower() in (f["name"] + f["key"]).lower()]
if not opts:
    st.warning("No formula matches.")
    st.stop()
keys = [f["key"] for f in opts]
idx = keys.index(qp) if qp in keys else 0
key = c[0].radio("Formula", keys, index=idx, format_func=lambda k: BY_KEY[k]["name"])
f = BY_KEY[key]

with c[1]:
    st.subheader(f["name"])
    st.caption(f"Category: {f['category']}")
    st.latex(f["latex"])
    st.markdown("**Variables**")
    st.table([dict(symbol=s, meaning=m, unit=u) for s, m, u in f["variables"]])
    st.markdown(f"**Background / derivation:** {f['background']}")
    st.markdown(f"**Assumptions:** {f['assumptions']}")
    st.markdown(f"**Limitations:** {f['limitations']}")
    st.markdown(f"**Application in the simulator:** `{f['application']}`")
    st.markdown("**Related glossary entries:** " + ", ".join(G[g]["en"] for g in f["glossary"] if g in G))
    for g in f["glossary"]:
        if g in G:
            st.page_link("pages/10_scientific_knowledge.py", label=f"↳ {G[g]['en']}", query_params={"term": g})

st.divider()
st.subheader("Calculator")
cols = st.columns(min(4, max(1, len(f["inputs"]))))
vals = {}
for i, inp in enumerate(f["inputs"]):
    with cols[i % len(cols)]:
        vals[inp["name"]] = st.number_input(f"{inp['label']} ({inp['unit']})" if inp["unit"] else inp["label"],
                                            min_value=float(inp["min"]), max_value=float(inp["max"]),
                                            value=float(inp["default"]), step=float(inp["step"]), format="%g",
                                            key=f"{key}_{inp['name']}")
try:
    out = f["compute"](**vals)
    r1, r2 = st.columns([1, 1])
    with r1:
        st.markdown("**Result**")
        st.table([dict(quantity=k, value=(f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)))
                  for k, v in out["result"].items()])
    with r2:
        st.markdown("**Mathematical steps**")
        for s in out["steps"]:
            st.code(s, language=None)
        st.markdown(f"**Physical interpretation:** {out['interp']}")
except Exception as e:  # invalid inputs are reported, never silently replaced
    st.error(f"Invalid input for this formula: {e}")

if f.get("sweep"):
    var, outk = f["sweep"]
    inp = next(i for i in f["inputs"] if i["name"] == var)
    lo, hi = float(inp["min"]), float(inp["max"])
    xs = np.logspace(np.log10(max(lo, 1e-6)), np.log10(hi), 60) if hi / max(lo, 1e-9) > 1e3 and lo > 0 else np.linspace(lo, hi, 60)
    ys = []
    for x in xs:
        try:
            v = f["compute"](**{**vals, var: float(x)})["result"].get(outk)
            ys.append(float(v) if v is not None else np.nan)
        except Exception:
            ys.append(np.nan)
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines"))
    fig.add_vline(x=vals[var], line_dash="dash")
    fig.update_layout(height=320, xaxis_title=f"{inp['label']} ({inp['unit']})", yaxis_title=outk,
                      title=f"Effect of {inp['label']} on {outk} (other inputs fixed)")
    if hi / max(lo, 1e-9) > 1e3 and lo > 0:
        fig.update_xaxes(type="log")
    show(fig)
