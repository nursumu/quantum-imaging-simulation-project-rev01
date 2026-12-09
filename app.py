"""Computational Comparison of Classical and Quantum Optical Imaging Channels
Using Synthetic Cell Models — Streamlit entry point.

    pip install -r requirements.txt
    streamlit run app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Quantum vs Classical Imaging Lab", page_icon="🔬", layout="wide")

P = lambda f, t, i: st.Page(f"pages/{f}", title=t, icon=i)
nav = st.navigation({
    "Overview": [P("01_home.py", "Home / Research Overview", "🏠")],
    "Sample": [P("02_cell_phantom.py", "Synthetic Cell Phantom", "🧫")],
    "Imaging channels": [
        P("03_classical_coherent.py", "Ch1 – Classical Coherent", "💡"),
        P("04_classical_correlated.py", "Ch2 – Classical Correlated", "🔀"),
        P("05_quantum_qmc.py", "Ch3 – Quantum Biphoton QMC", "⚛️"),
        P("06_classical_dic.py", "Ch4 – Classical DIC", "🌗"),
        P("07_quantum_phase_dic.py", "Ch5 – Quantum Phase/DIC", "🌀"),
        P("08_centroid_analysis.py", "Centroid & Conditional Analysis", "🎯"),
    ],
    "Analysis": [
        P("09_comparative_analysis.py", "Comparative Analysis", "📊"),
        P("12_experiment_manager.py", "Simulation Experiments", "🧪"),
        P("13_results.py", "Results & Reports", "📁"),
    ],
    "Knowledge": [
        P("10_scientific_knowledge.py", "Scientific Knowledge Center", "📚"),
        P("11_formula_explorer.py", "Formula Explorer", "🧮"),
        P("14_methodology.py", "Methodology & Validation", "✅"),
        P("15_references.py", "References & Documentation", "🔖"),
    ],
})
nav.run()
