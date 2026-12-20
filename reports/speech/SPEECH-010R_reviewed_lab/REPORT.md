# SPEECH-010R — G3.3 Sparse Causal Temporal Eligibility

## Decision

**Numerical route: PASS. Candidate quality: INCONCLUSIVE at the predeclared float32 resolution.** The single protected CPU job completed all requested primary cases, both challenge cases, and both controls, and saved their records. Its final completion-telemetry append failed because a NumPy boolean was not JSON serializable. The launcher therefore reports exit code 1 and has no final COMPLETE row, but the append-only experiment rows are complete. No retry was made.

The sparse candidate was not installed into Mesh.learn. Counterfactual R changes were applied only to fresh disposable tiny Mesh instances. Production source, physiology, event gates, checkpoint state, and the default-off normalization VJP were untouched.

## Route and numerical validation

- 12/12 primary fixtures (20261300–20261311) and 2/2 separately reported challenge fixtures (20261256, 20261266) completed with PASS_NUMERICAL_CASE.
- All 14 exact baseline replays, SLL credit captures, and Mesh local-step references passed. The SLL credit maximum absolute error against the pinned legacy reference was `3.77e-9`; maximum zonal and recurrent Mesh local-step errors were `4.98e-8` and `5.13e-8`, respectively.
- Retention was 0.70 on every physical tick. No primary branch had a winner tie, clamp boundary, or unstable source/clamp signature. All 12 primary cases were eventful; two had zero exact recurrent sensitivity and zero candidate direction.
- On informative primary cases, float64 finite differences and dense exact directional derivatives agreed within `8.03e-12` maximum absolute error across the measured method/budget arms. That dense path is a research reference only.
- At fixed R L2 budgets `1e-4` and `1e-3`, actual float32 budget error stayed below `2.10e-8`; recurrent row-sum error stayed below `5.96e-8` for primary cases (limit `2e-7`). Active masks and graph topology stayed fixed; frozen E/T/W/Z scoring checks passed.
- The recurrent-only control passed: recurrent Mesh activity was nonzero (`0.9549` norm), no final zonal source was present, SLL was eventless, all E/T/W/Z/R deltas were zero, and candidate credit/update was zero. The separate zero-credit/zero-sensitivity control passed.

## Candidate versus legacy

The comparison uses actual SLL target NLL on real Mesh replays with frozen decoder weights and zonal weights. Each row uses the same legacy SLL credit and chemistry for both R directions, with the legacy direction taken from actual Mesh.learn on a disposable learner. The candidate uses sparse destination-diagonal traces. The fixed-target fixtures are diagnostic comparisons, not held-out generalization tests.

| Primary R budget | Requested | Informative pairs | Candidate wins | Legacy wins | Unresolved | Zero exact sensitivity | Median candidate − legacy gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1e-4` | 12 | 10 | 0 | 0 | 10 | 2 | `1.23e-9` |
| `1e-3` | 12 | 10 | 0 | 0 | 10 | 2 | `1.29e-8` |

Every informative primary pair had a positive raw target-NLL gain for both methods, and the candidate's raw gain was larger in all 10 pairs at both budgets. However, **all paired differences were within the specified `1e-7` resolution**, so none qualifies as a candidate or legacy win. At `1e-3`, two candidate arms and one legacy arm individually exceeded the absolute gain resolution, but their paired differences still did not. The evidence supports correct numerical implementation and a small directional trend; it does not establish a useful advantage.

The two challenge seeds are not counted as primary evidence. Their paired outcomes were unresolved at both budgets and had mixed raw candidate-minus-legacy signs.

## Job and provenance

- Exactly one newly authorized model job was started; no retry. Parent watchdog: 120 seconds, not triggered. Runner runtime before final telemetry error: about 4.49 seconds.
- Resource preflight cap: `2,855,146,291` bytes (minimum `2,000,000,000`); protected limiter peak: `1.01 GB`; CPU cap 40%, Torch thread count 1, CUDA hidden and uninitialized.
- All 23 pure/NumPy/mock tests passed before the job. The task archive and all 12 task manifest file hashes matched.
- Mesh SHA-256 before/after: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`.
- SLL SHA-256 before/after: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.
- The final job row failed with `TypeError: Object of type bool is not JSON serializable` on `zero_sensitivity_control`. This occurred after all 12 primary cases, both challenges, A_summary, paired_summary, and both controls had been durably appended. Raw data and this serialization error are preserved separately; no experiment result was discarded.

## Scope limits and next decision

This does not establish speech quality, trainability, held-out generalization, or production safety. The 12 primary seeds overlap the prior offline candidate sweep and are a cross-implementation reproduction set, not independent evidence for the 112/120 claim. Normalization VJP remained default OFF; corrected smooth credit and dense sensitivity were used only as research references. SPEECH-011 was not started.

Architectural decision: retain the candidate as an isolated research implementation. Do not replace Mesh.learn based on this run. If further evaluation is authorized, first fix only the final JSON serialization of the completion record, then choose a genuinely held-out target/fixture set with adequate float32-resolvable effect; do not repeat S009/S009R or retune per case.
