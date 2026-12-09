import json

import pandas as pd
import streamlit as st

from experiments.reproducibility import ROOT

st.title("✅ Methodology & Validation")

t = st.tabs(["Validation report", "Models & approximations", "Fair-comparison protocol", "Statistics"])
with t[0]:
    f = ROOT / "results" / "reports" / "validation_report.json"
    if st.button("Run the full validation suite now (≈30–60 s)"):
        with st.spinner("Running pytest validation suite…"):
            from validation.run_all import main
            main()
    if f.exists():
        r = json.loads(f.read_text())
        (st.success if r["failed"] == 0 else st.error)(f"{r['passed']} passed, {r['failed']} failed — {r['when']}")
        df = pd.DataFrame(r["tests"])
        df["module"] = df.test.str.split("::").str[0].str.replace("validation/", "")
        st.dataframe(df[["module", "test", "outcome", "duration", "message"]], hide_index=True, width="stretch")
        st.caption("A model is labelled 'validated' only if its tests pass. Acceptance criteria: ≤ 1 % relative error in "
                   "noise-free analytic checks, ≤ 2 % change of designated metrics under 256 → 512 grid refinement, "
                   "probability normalisation within numerical tolerance, Monte Carlo deviations within sampling uncertainty.")
    else:
        st.warning("No validation report yet.")
with t[1]:
    st.markdown(open(ROOT / "docs" / "METHODS.md", encoding="utf-8").read())
with t[2]:
    st.markdown("""
* **Equal incident sample dose.** Ch1/Ch2/Ch4: N photons hit the sample. Ch3-both and Ch5: N/2 pairs (2 photons
  per pair cross the sample). Ch3-heralded: N pairs (only the signal photon crosses). Reference-arm photons (Ch2,
  heralded idlers) and off-sample calibration photons are reported separately as source consumption, never as dose.
* **Equal acquisition time** (10 s main block). Multi-offset DIC programmes divide both dose and time between settings.
* **All losses booked**: absorbed, scattered, outside NA, detector inefficiency, rejected/post-selected events.
* **Infeasible conditions are flagged**, never silently changed (source pair-rate limit, detector saturation).
* **Compatible observables only**: absorption channels (Ch1, Ch2, Ch3) estimate T; phase channels (Ch4, Ch5) estimate
  δφ; quantum phase is compared with classical DIC, never with intensity imaging.
* **Common prior for phase estimation**: all phase estimators search |δφ| < π/2; pixels without any count return an
  uninformative uniform draw so that 'no data' cannot masquerade as 'phase = 0'.
""")
with t[3]:
    st.markdown("""
* 100 independent Monte Carlo repetitions per condition; seeds `SeedSequence(seed, (condition, repetition, channel))`.
* RMSE per condition = √(mean over repetitions of squared error); 95 % percentile bootstrap (B = 2000).
* Quantum/classical RMSE ratio: **paired** bootstrap over repetitions; two-sided bootstrap p-value for ratio = 1.
* Holm step-down correction over the confirmatory family (H1: Ch3-both vs Ch1, H2: Ch5 vs Ch4).
  Everything else is labelled exploratory.
* Classification: CI < 1 → quantum advantage (practical if upper ≤ 0.90); CI > 1 → classical advantage;
  CI ∋ 1 → no established difference; confirmatory advantages additionally need Holm p < 0.05.
* SSIM is available only as a secondary visual metric and is never combined with phase errors.
""")
