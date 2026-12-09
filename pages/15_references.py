import pandas as pd
import streamlit as st

from knowledge.references import REFERENCES
from experiments.reproducibility import ROOT

st.title("🔖 References & Documentation")
st.caption("Literature findings are distinguished from this project's computational hypotheses. DOIs are shown only "
           "where verified against publisher/repository records; nothing is invented.")

st.subheader("Project literature")
for r in [r for r in REFERENCES if r["verified"]]:
    with st.container(border=True):
        st.markdown(f"**{r['authors']} ({r['year']}).** *{r['title']}*. {r['venue']}. "
                    f"[doi:{r['doi']}](https://doi.org/{r['doi']}) ✅ verified")
        st.markdown(f"- **Reported finding ({r['kind']}):** {r['finding']}")
        st.markdown(f"- **Relation to this project (computational hypothesis, not a reproduction):** {r['project_use']}")

st.subheader("Background (DOI not verified here)")
st.dataframe(pd.DataFrame([dict(authors=r["authors"], year=r["year"], title=r["title"], type=r["kind"], used_for=r["project_use"])
                           for r in REFERENCES if not r["verified"]]), hide_index=True, width="stretch")

st.subheader("Documentation")
for name in ("README.md", "docs/METHODS.md"):
    p = ROOT / name
    if p.exists():
        with st.expander(name):
            st.markdown(p.read_text(encoding="utf-8"))
