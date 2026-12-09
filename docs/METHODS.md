# Methods, models and approximation register

All quantities are computed by executable models; nothing shown in the platform is a decorative or random
placeholder. Units: µm, s, rad. Main block: λ = 810 nm, NA = 0.40, FOV 51.2 × 51.2 µm², 256² simulation grid
(0.2 µm), 64² detector pixels (0.8 µm), T_acq = 10 s.

## 1. Synthetic phantom
* Three scene classes (absorption-dominant, phase-dominant, mixed) with membrane, cytoplasm, nucleus,
  organelle-like disks and a two-disk test target of known separation (default 2 µm disks, 2.6 µm apart).
* Complex transmission t = √T e^{iφ}, φ = 2πΔn d/λ, A = 1 − T − S (scattering S kept separate; default 0).
* tanh-smoothed edges (0.15 µm) and cell-centred grid sampling → detector-pixel geometry identical under grid
  refinement (256 → 512 changes all designated metrics by < 0.3 %).

## 2. Channel models
| Channel | Forward model | Estimator |
|---|---|---|
| Ch1 | ASM/pupil coherent imaging, pixel integration, Poisson + background + dark (+ readout for cameras) | T̂ = (N − ⟨b+d⟩)/(ηn) |
| Ch2 | pseudo-thermal common modulation (exponential speckle, ℓ_c), signal + reference arms, Poisson conditioned on intensity | ratio (differential) and covariance estimators |
| Ch3 | double-Gaussian biphoton; heralded marginal by exact Gaussian-Schell tilt sum; both-photon marginal by validated semi-analytic model; window efficiency, accidentals, delayed-window subtraction | T̂ or √ of coincidence ratio vs off-sample calibration |
| Ch4 | sheared fields (exact Fourier shift), coherent imaging per arm, two ports, visibility, offsets, drift | per-pixel Poisson ML |
| Ch5 | N=2 path-NOON in shear arms; pixel-local two-photon parity detection; q², 2q(1−q), (1−q)² outcomes; accidentals | per-pixel Poisson ML with 2δφ |

## 3. Derivation used for the biphoton reduced state
For ψ(x_s, x_i) ∝ exp[−a(x_s+x_i)² − b(x_s−x_i)²] with a = 1/(16σ_p²), b = 1/(4σ_c²):
J(x₁,x₂) = ∫ψ(x₁,x)ψ*(x₂,x)dx ∝ exp[−x̄²·8ab/(a+b) − Δ²(a+b)/2], i.e. a Gaussian Schell model with
σ_I² = (a+b)/(16ab) and coherence length ℓ² = (a+b)/(a−b)². Writing μ(Δ) = Σ_q S(q)e^{i2πqΔ} gives the exact
incoherent sum of tilted coherent images used for the heralded marginal (validated: agreement with the
discretised exact computation to < 10⁻⁴ when the envelope is inside the FOV).

When both photons cross the sample, tracing out the idler with complete collection gives
J_eff(r₁,r₂) = J_GSM(r₁,r₂)·T_eff((r₁+r₂)/2), T_eff = T ⊛ Gaussian(σ_e = 1/(2√(a+b))). The midpoint factor is
approximated by √(T_eff(r₁)T_eff(r₂)) (slowly varying). **Validated against the exact 64⁴ two-photon amplitude
(including the idler pupil): maximum deviation ≤ 1.5 %** (test_quantum.py).

Schmidt number per axis: K = (r + 1/r)/2, r = 2σ_p/σ_c; K_2D = K². Default σ_p = 30 µm, σ_c = 1 µm →
K_2D ≈ 900. A full 256²×256² complex128 amplitude would need 64 GiB, hence the methods above.

## 4. Approximation register
| # | Approximation | Where | Justification / check |
|---|---|---|---|
| 1 | Thin sample, scalar, aberration-free optics | all | standard; documented limitation |
| 2 | Periodic FFT boundaries | propagation | cell inside FOV with background margin |
| 3 | Speckle grain ≥ resolution (multiplicative illumination) | Ch2 | ℓ_c = 2 µm ≥ λ/NA |
| 4 | Off-sample calibration maps noise-free | Ch1–Ch3 | reported as calibration photons, not dose |
| 5 | Both-photon marginal: slowly-varying midpoint factor, idler fully collected | Ch3 | ≤ 1.5 % vs exact 4-D |
| 6 | Joint for event records on 64² grid, point-sampled at pixel centres | centroid page | amplitude band-limited (NA/λ < Nyquist) |
| 7 | Pixel-local two-photon detection, number-resolving parity readout | Ch5 | documented; ideal N=2 limit |
| 8 | Linear detectors, no dead time; saturation flagged as infeasible | all | max pixel rate 10⁷ /s |
| 9 | Multi-pair events enter through singles-based accidentals | Ch3, Ch5 | warning when > 0.1 pairs per window |
| 10 | Common prior |δφ| < π/2 for all phase estimators | Ch4, Ch5 | fairness: same prior knowledge |

## 5. What the platform does **not** claim
No biological or clinical conclusions; no reproduction of the cited experiments; Cramér–Rao bounds are reported
as bounds for unbiased estimators only.
