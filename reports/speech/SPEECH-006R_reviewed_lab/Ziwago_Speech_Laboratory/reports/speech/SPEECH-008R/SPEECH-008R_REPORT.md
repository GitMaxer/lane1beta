# SPEECH-008R — isolated G3.1 SLL acceptance

**Result:** `PASS — isolated SLL mathematical/runtime subgraph`  
**Scope:** 1 protected SLL job; no retry; no SPEECH-009.  
**Language quality / held-out speech:** not measured.

## Executive result

The architect-supplied runner passed the actual `SpikingLanguageLoop.predict()` and `learn()` paths on fixed synthetic frames, with normalization credit OFF and ON from identical initial weights. All 24 case rows and four boundary rows were saved; there were no runtime errors. The normalization VJP, temporal mapping, Mesh-input credit, mock apical inputs, and actual local parameter updates matched their independent formulas within the runner's declared tolerances.

The candidate remains **default OFF** and exists only in the reviewed lab copy. Production SLL stayed at its pinned hash. The result accepts the mathematical/runtime SLL subgraph; it does not demonstrate useful speech, held-out generalization, or learning by the organism's real Mesh.

## Source, API, and resource preflight

Task ZIP SHA-256: `e4567d01f3da8cbe2cc08461ae26696e87a5c404339129e666c2f055ad0da0bc`; all 11 package manifest hashes verified.

| Item | Before | After | Result |
|---|---|---|---|
| Reviewed-lab `spiking_language.py` | `e5daf27e2fd45d6ea937573a2835faab2ed00bf11292d576c6329590666fc3ee` | same | unchanged |
| Production `spiking_language.py` | `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4` | same | unchanged |
| `tools/limited_run.py` | `e3ea714399b1fbcd56e6a2814d55ed55e9a72e3043951d62b9b3af09512a6ee7` | same | unchanged |

Static API checks confirmed constructor, `predict`, `learn`, `cortical_features`, temporal mapper, and the runner's required runtime fields. The imported source path is checked again inside the protected runner. `normalization_credit_enabled` is a class-level `False`, not a persistent instance/checkpoint field.

The lightweight preflight imported no PyTorch and passed **12/12** tests. It computed a 2,390,171,648-byte cap, above the 2,000,000,000-byte minimum. The actual Job Object used the same RAM/CPU caps (55% total RAM, 40% available RAM, 40% CPU), with a 120-second watchdog and one Torch thread. Peak process memory was 0.99 GB under a 2.39 GB cap; process exit code was 0.

## Runtime matrix and causal checks

- **24 cases**: 2 seeds × 6 tick lengths (1, 2, 3, 4, 5, 7) × all/mixed event masks; **22 unique seed/tick/mask inputs** because the one-tick mixed mask equals the all-eventful mask.
- **4 boundaries**: all-eventless recurrent-only, zero latent, sub-epsilon latent, and nonfinite latent.
- OFF/ON arms had identical initial E/T/W weights. Forward features/logits, rate mapping, and W update were identical; the event mask was preserved. Masked ticks had exactly zero raw credit.
- All **5,696 checked tensors** were CPU; 508 CUDA-initialization checks remained false. The runner did not query `torch.cuda.is_available()`.
- Eventless mode left E/T/W unchanged and called neither Mesh nor apical receivers. Zero, sub-epsilon and nonfinite latent cases failed closed before E/T/W changes. The test scope is the preallocated SLL vocabulary and its E/T/W tensors, not full organism transactionality.

### Gradient and update agreement

Across all 24 cases, corrected raw tick credit versus float64 autograd had maximum relative L2 error **4.15×10⁻⁷** (limit `1×10⁻⁴`); maximum absolute error was `2.99×10⁻¹⁰`. Legacy direct credit had median relative error **9.16**. Corrected z, E, T, and W gradients also agreed with autograd; their maximum relative errors were `1.42×10⁻⁷`, `2.76×10⁻⁷`, `1.67×10⁻⁷`, and `2.40×10⁻⁷`, respectively.

Actual mapped pattern/rate credits and mock Mesh/apical receiver inputs passed the runner's comparisons. Actual E/T/W changes were nonzero in every case and matched predicted float32-rounded changes. For the ON arm, maximum elementwise delta errors were:

| Parameter | Maximum absolute error | Minimum observed update norm |
|---|---:|---:|
| E | `1.14×10⁻¹³` | `7.44×10⁻⁶` |
| T | `1.86×10⁻⁹` | `2.06×10⁻⁵` |
| W | `1.86×10⁻⁹` | `6.35×10⁻²` |

Each apical input and gate receiver vector was compared against the expected clipped mean tick credit and passed. Exact per-case apical vector error values were not serialized; the JSONL preserves the scalar apical norms and all completed cases.

## Single-step counterfactual: direction versus step size

All comparisons use the same synthetic frame and target, not held-out speech. The task's absolute tie tolerance was `1×10⁻¹²`.

| Comparison | Corrected wins | Ties | Corrected losses | Median ΔNLL (corrected − legacy) |
|---|---:|---:|---:|---:|
| Equal L2 encoder budget | 17 | 0 | 7 | `−2.31×10⁻¹⁰` |
| Existing fixed learning rate/modulation | 0 | 0 | 24 | `+3.49×10⁻⁶` |

The corrected direction usually helped under an equal parameter-norm budget, but the margin was extremely small. At the unchanged production step size the corrected one-step NLL was worse in all 24 synthetic cases. The raw corrected credit and resulting E/T steps are smaller at ordinary latent norms; this report does not retune the learning rate or claim a quality improvement.

## Small-norm credit magnitude

The supplied **offline float64 NumPy** counterfactual has 24 rows, half at input scale 1 and half at `1×10⁻⁴`. It is not a live SLL/Mesh measurement. Median corrected raw credit norm rose from **0.00181** at median latent norm **9.09** to **18.10** at median latent norm **9.09×10⁻⁴** — a **9,986×** increase. Legacy raw credit stayed around `0.0161` in both groups. The runtime eventful cases had latent norms from **6.33 to 11.87**; the small-norm branch was exercised only at invalid/near-epsilon boundaries, where the experimental path rejected the update.

This confirms the expected `1/||z||` magnitude sensitivity. The epsilon, clipping, and learning rate were left unchanged. No claim is made about safety or learning with very small but nonzero live representations; that needs a separately authorized experiment.

## Limitations and next boundary

- Frames, Mesh, and cortical columns were synthetic fixtures/mocks. A real Mesh or apical synaptic weight update was **not measured**.
- No full organism, checkpoint, biological spikes, language training, held-out speech, or generation-quality test was run.
- The fixed-step counterfactual is a small synthetic regression, not evidence that speech got worse or better.
- The VJP remains experimental and OFF by default. Production and physiology were not changed.
- SPEECH-009 and eligibility-trace work are not started; they require a separate architect decision.
