# Computational Comparison of Classical and Quantum Optical Imaging Channels Using Synthetic Cell Models

*Sentetik Hücre Modelleri Üzerinden Kuantum ve Klasik Optik Görüntüleme Kanallarının Hesaplamalı Karşılaştırılması* — MSc thesis research platform (version 0.1.0).

An interactive, fully computational platform that compares five optical imaging channels on one shared synthetic cell
phantom under **equal incident sample photon dose and equal acquisition time**, with loss, background, detector noise
and Monte Carlo uncertainty. Every number shown comes from an executable model; nothing is decorative.

## Install and run (GNU/Linux, CPU only, no paid services)

```bash
pip install -r requirements.txt
streamlit run app.py                     # open the root URL first after a server start (see Troubleshooting)
python -m validation.run_all             # 58 automated validation tests -> results/reports/validation_report.json
python -m experiments.parameter_sweeps --n-mc 100          # core 180-condition sweep (~25 min on 2 cores)
python -m experiments.parameter_sweeps --resume <EXP-ID>   # resume an interrupted sweep
```

## Structure (as specified; additions justified)

```
app.py                      Streamlit entry (st.navigation, 15 pages in 5 sections)
config.py                   (added) single source of shared parameters: dose, time, optics, noise, seeds
pages/01_home … 15_references
models/        cell_phantom, optical_transmission, coherent_imaging (Ch1), classical_correlation (Ch2),
               biphoton_qmc (Ch3), classical_dic (Ch4), quantum_phase_dic (Ch5)
quantum/       biphoton_state, schmidt_decomposition, entanglement, joint_probability, coincidence_detection
calculations/  optical_propagation (ASM), photon_statistics, detector_model, noise_model, phase_estimation (ML),
               centroid, fisher_information, image_metrics, monte_carlo (bootstrap, Holm, classification)
knowledge/     glossary (82 entries, EN/TR), formulas (31, each with calculator), concept_visualizations (14), references
experiments/   experiment_manager, parameter_sweeps, reproducibility, accounting (added: photon/time books)
validation/    test_optics, test_classical, test_quantum, test_dic, test_statistics, test_convergence, run_all
docs/METHODS.md (added) model derivations and approximation register
results/       experiments/<ID>/ (config, meta, raw reps, accounting, summary, channels), figures/, reports/
```

## Development checklist

| Feature | Status |
|---|---|
| Phantom: 3 scene classes, t = √T e^{iφ}, φ = 2πΔn d/λ, A/S separated, presets, ROIs | ✅ validated |
| Ch1 coherent imaging (ASM + pupil, pixel integration, Poisson/background/dark/readout) | ✅ validated |
| Ch2 classical correlated control (ratio + covariance estimators, c = 0 control, Cauchy–Schwarz) | ✅ validated |
| Ch3 N=2 QMC: heralded (exact GSM tilt sum) and both-photon (semi-analytic, ≤ 1.5 % vs exact 4-D); Schmidt, EPR witness, QuTiP cross-check, time-tag accidentals, separable & product controls | ✅ validated |
| Ch4 classical DIC / Ch5 N=2 NOON phase: offsets, visibility, drift, accidentals, per-pixel ML, Fisher/CRB | ✅ validated |
| Centroid & conditional analysis (A–E) on one event record set, exact calibration maps | ✅ implemented (64² joint grid) |
| Photon & time accounting, infeasibility flags | ✅ |
| Monte Carlo (100 reps), paired bootstrap CIs, Holm, advantage maps | ✅ validated |
| Core 180-condition sweep | ✅ run (`EXP-20261207-113614-0fd5c3`) |
| Knowledge Center, Formula Explorer, cross-page links | ✅ |
| Experiment manager (create, chunked run/resume, compare versions), CSV/JSON/PNG/report export | ✅ |
| Secondary sweeps (532 nm, NA 0.25/0.65, shear, visibility, window, σ_c) | 🟡 runnable from the Experiment Manager / pages; batch results not yet produced |
| Two-disk separation estimator (RMSE of separation) | 🟡 dip-contrast vs separation only |
| Multi-parameter Fisher matrix with nuisance parameters; ROC curves | ⏳ pending |

## Core-sweep results (computational, synthetic phantoms; n = 100 per condition)

Fixed: 810 nm, NA 0.40, 10 s, σ_c = 1 µm, V_classical 0.98, V_quantum 0.90. Ratio = RMSE_quantum / RMSE_classical.

* **H1 (Ch3 N=2 both-photon vs Ch1, test-feature absorption RMSE, 120 conditions):** 33 practical quantum advantage,
  47 classical advantage, 40 no established difference (incl. 12 not significant after Holm). The quantum gains sit
  almost entirely at high background (B/S = 10, and B/S = 1 at η ≥ 0.7, 10⁵ photons): coincidence filtering removes
  uncorrelated background. At low background the classical channel wins, most clearly at 10⁶ photons, because
  the finite pair-correlation width (σ_c = 1 µm) blurs the T² contrast of a 2 µm feature — a systematic error that
  dominates once shot noise is small — and at η ≤ 0.3 because of the η² penalty.
* **H2 (Ch5 N=2 NOON vs classical DIC, phase RMSE, 120 conditions):** 32 quantum advantage (29 practical), 24 classical
  advantage, 2 no difference, **62 'both uninformative'** (all 10⁴-photon conditions and low-η conditions at 10⁵ —
  both estimators near the prior). Quantum advantage needs η ≳ 0.7 or substantial background; classical DIC wins at
  η ≤ 0.5 with low background, consistent with the Fisher break-even η* = V_c²/(2V_q²) ≈ 0.59.
* **H4 (entangled vs correlated-separable control):** 80/120 no established difference. The 37 entangled-better
  conditions (10⁶ photons, η ≥ 0.5) come from imaging blur of the separable (incoherent) control, not from lower
  noise; the background-rejection gain of H1 is reproduced by the separable control, i.e. it is a pair-correlation
  (photon-number) effect, not an entanglement effect.
* All 1440 channel-condition accounting records are feasible under the declared source (10⁷ pairs/s) and detector
  (10⁷ counts/s/pixel) limits.

Full tables: Results & Reports page, `results/experiments/<ID>/summary.csv`, report in `results/reports/`.

## Key approximations (see docs/METHODS.md)
Thin-sample scalar optics; noise-free off-sample calibration; both-photon marginal by a validated slowly-varying
approximation; pixel-local two-photon parity detection for Ch5; 64² joint grid for event records; common prior
|δφ| < π/2 for all phase estimators.

## Troubleshooting
Streamlit's legacy `pages/` auto-discovery is only active until `app.py` has executed once in a server process. Open the
root URL first after starting the server; deep links (e.g. `/scientific_knowledge?term=fisher`) work afterwards.

## License
MIT (see LICENSE).
