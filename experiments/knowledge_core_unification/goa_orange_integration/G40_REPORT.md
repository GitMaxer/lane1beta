# G40 – explicit conditional uncertainty propagation over partial charts

For retained W at hop, known input overlap error e, unknown intermediate
complement radius R, next map overlap error ε, propagate
e_next ≤ ||B P W||₂ e + ||(I-BᵀB)P W||₂ R + ε
(plus stated float64 numerical margin). Each ε/R is an explicit caller
hypothesis, not a CAL-proven guaranteed held error. The second term exposes
leakage from unresolved directions instead of treating approximate
nullspace as exact. Numerical tolerance default1e-10; optional explicit
1e-7 permits tiny leakage with the corresponding conditional term.
No full complement, factual certainty or execution permission.

30 actual HKB controlled two-hop panels, 360 held candidates:
- Aligned/mixed clean144/144 admitted strict and bounded, unknown0/1
  respectively; all conditional error bounds cover observations.
- Nearly mixed72/72 previously no exact known direction, bounded
  mode retains rank1 unknown1, median observed error1.52e-9, conditional
  bound .010000060; all72 cover under independently audited assumptions.
- Orthogonal72/72 still refuse.
- Aligned wrong held source72/72 conditionally rank2, but actual error
  .07071 exceeds .01000 bound; none satisfy declared ε assumption.
  Do not reinterpret this as a source-authenticity certificate.

All216 admitted clean conditional bounds covered when declared map error
and complement radius hold. Hidden intermediate/target read only after
projection for audit. Controlled fixture; no energy, native or causal claim.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_transport_error_bounds
