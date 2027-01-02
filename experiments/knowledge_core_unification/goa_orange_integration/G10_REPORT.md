# G10 — Deterministic stereographic 64D role encoding versus FPE

The earlier actual HAPT FPE experiment was weaker than raw Euclidean. This phase tests a different local geometry without enlarging the input: for each typed role, use the unit-sphere stereographic lift `φ(x) = (2x,1−||x||²)/(1+||x||²)` after FIT-only scaling, zero-pad to the existing role widths (24/24/16), and pass through the original 64D native HarmonicCode / existing C reader and unchanged ZAP activation. Its cosine satisfies `φ(x)·φ(y) = 1−2||x−y||²/((1+||x||²)(1+||y||²))`; no periodic FPE alias but distant points approach the same pole. The implementation refuses extreme radii/nonfinite/unsupported dimensions. This is a deterministic role-coordinate hypothesis, not a linguistic code or learned semantic representation.

2/2 tests, including 30 exact analytical kernel checks within native FP32 tolerance, unit norm, 64D and radius/width refusal. Actual HAPT 358 source windows / 30 participants, 3 independent new actor-disjoint FIT/CAL/HELD splits and one entire activity omitted. Both sphere and FPE use same 256D page payload, role widths, observations and 3-factor CAL scale search budget; standardized raw Euclidean retains all 24 original continuous features at less memory and is a strong control. Synthetic native-component Event receipts are not physical events. Labels only score and select CAL threshold/scale; no HELD tuning.

| Method | Known top-1 (no refusal) | Correct known admissions | Wrong known admissions | Unknown refused | False unknown admits | Median query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 283/327 | 165/327 | 19 | 59/64 | 5 | 3.52 ms |
| FPE | 246/327 | 126/327 | 17 | 57/64 | 7 | 3.79 ms |
| Raw Euclidean | 287/327 | 117/327 | 9 | 60/64 | 4 | 0.011 ms |

Stereographic option improves several measured native-layout physical retrieval criteria over calibrated FPE, with smaller encoder numeric metadata (24 bytes of scales vs spectra, shared FIT standardization not counted). Raw Euclidean remains superior top-1, more conservative and far faster for this particular direct sensor task. More known admissions do not imply fewer total false admissions. **Neither sphere nor FPE is promoted as a general default**, and no semantic advantage proved. HAPT subjects recur across split seeds. Preserve the 64D C interface as an optional bounded role geometry, compare future learned effects on genuinely new source families.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_sphere_lift -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_sphere_lift --hapt /path/to/uci-hapt.zip
```
