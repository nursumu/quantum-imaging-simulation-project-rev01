import streamlit as st

from knowledge.glossary import GLOSSARY, CATEGORIES, BY_KEY, search
from knowledge.formulas import BY_KEY as FORMULAS
from knowledge.references import cite
from knowledge.concept_visualizations import CONCEPTS, MODEL
from utils.visualization import show, FORMULA_PAGE

st.title("📚 Scientific Knowledge Center")
st.caption("Scientific Glossary, Physical Concepts & Mathematical Formula Library")

CHANNEL_PAGES = {"ch1": "pages/03_classical_coherent.py", "ch2": "pages/04_classical_correlated.py",
                 "ch3": "pages/05_quantum_qmc.py", "ch4": "pages/06_classical_dic.py", "ch5": "pages/07_quantum_phase_dic.py",
                 "phantom": "pages/02_cell_phantom.py", "centroid": "pages/08_centroid_analysis.py"}


def render(g, expanded=False):
    with st.expander(f"**{g['en']}** · {g['tr_name']}  —  _{g['category']}_", expanded=expanded):
        c = st.columns([3, 2])
        with c[0]:
            st.markdown(f"**1. English term:** {g['en']}")
            st.markdown(f"**2. Türkçe açıklama:** {g['tr']}")
            st.markdown(f"**3. Scientific definition:** {g['definition']}")
            st.markdown(f"**4. Physical interpretation:** {g['interpretation'] or '—'}")
            if g["math"]:
                st.markdown("**5. Mathematical representation:**")
                st.latex(g["math"])
            st.markdown(f"**6. Unit:** {g['unit']}")
            st.markdown(f"**7. Example:** {g['example'] or '—'}")
        with c[1]:
            st.markdown("**8. Related concepts:**")
            for r in g["related"]:
                if r in BY_KEY:
                    st.page_link("pages/10_scientific_knowledge.py", label=f"↳ {BY_KEY[r]['en']}", query_params={"term": r})
            st.markdown("**9. Related simulation channel(s):**")
            for ch in g["channel"]:
                if ch in CHANNEL_PAGES:
                    st.page_link(CHANNEL_PAGES[ch], label=f"→ {ch}")
                else:
                    st.caption(ch)
            if g["formulas"]:
                st.markdown("**Formulas:**")
                for fk in g["formulas"]:
                    if fk in FORMULAS:
                        st.page_link(FORMULA_PAGE, label=f"🧮 {FORMULAS[fk]['name']}", query_params={"formula": fk})
            st.markdown("**10. References:**")
            for r in g["refs"]:
                st.caption(cite(r))


qp = st.query_params
term = qp.get("term")
if term and term in BY_KEY:
    st.info(f"Linked from a simulation page: **{BY_KEY[term]['en']}**")
    render(BY_KEY[term], expanded=True)

t = st.tabs(["Glossary", "Concept visualisations"])
with t[0]:
    c = st.columns([2, 1])
    q = c[0].text_input("Search (English or Turkish)", "")
    cat = c[1].selectbox("Category", ["All"] + CATEGORIES)
    res = [g for g in search(q) if cat == "All" or g["category"] == cat]
    st.caption(f"{len(res)} of {len(GLOSSARY)} entries")
    for g in res:
        render(g)
with t[1]:
    name = st.selectbox("Concept", list(CONCEPTS))
    fn = CONCEPTS[name]
    kw = {}
    if name == "Electromagnetic wave":
        kw = dict(wavelength_nm=st.slider("λ (nm)", 400, 1200, 810), amplitude=st.slider("amplitude", 0.1, 2.0, 1.0),
                  phase=st.slider("phase (rad)", 0.0, 6.28, 0.0))
    elif name == "Wave–particle duality":
        kw = dict(n_photons=st.select_slider("detected photons", [10, 50, 200, 1000, 5000, 20000], 200))
    elif name in ("Coherent vs incoherent light",):
        kw = dict(na=st.slider("NA", 0.2, 0.9, 0.4), sep_um=st.slider("separation (µm)", 0.5, 3.0, 1.2))
    elif name == "Diffraction":
        kw = dict(na=st.slider("NA", 0.1, 0.9, 0.4))
    elif name == "Optical interference":
        kw = dict(V=st.slider("V", 0.0, 1.0, 0.9), n_photon=st.radio("photon number", [1, 2], horizontal=True))
    elif name == "Classical vs quantum correlation":
        kw = dict(c=st.slider("classical contrast c", 0.0, 1.0, 1.0))
    elif name == "Biphoton joint probability (signal–idler)":
        kw = dict(sigma_p=st.slider("σ_p (µm)", 1.0, 10.0, 5.0), sigma_c=st.slider("σ_c (µm)", 0.2, 5.0, 1.0))
    elif name == "Coincidence detection":
        kw = dict(R=st.select_slider("singles rate (/s)", [1e3, 1e4, 1e5, 1e6, 1e7], 1e5),
                  jitter=st.slider("jitter (ns)", 0.01, 1.0, 0.3))
    elif name == "Poisson statistics":
        kw = dict(mu=st.slider("μ", 0.1, 100.0, 5.0))
    elif name == "DIC phase measurement":
        kw = dict(shear=st.slider("shear (µm)", 0.1, 1.0, 0.4))
    elif name == "Fisher information":
        kw = dict(V=st.slider("V quantum", 0.7, 1.0, 0.9), eta=st.slider("η", 0.1, 1.0, 0.7))
    fig, label = fn(**kw)
    (st.success if label == MODEL else st.info)(f"{label}" + (" — computed with the simulator's own functions"
                                                              if label == MODEL else " — schematic, not a simulation result"))
    show(fig)
