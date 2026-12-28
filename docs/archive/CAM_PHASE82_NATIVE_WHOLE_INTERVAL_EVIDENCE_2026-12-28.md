# CAM LXXXII: exact native bitemporal whole-interval evidence

## Mechanism
Extend native context-qualified point validity to finite half-open query interval [a,b), as seen at acquired-time cutoff k. Split only on relevant compatible version boundaries known by k; evaluate each elementary subinterval at its exact left endpoint (no floating-point midpoint; integer >2^53 focused regression). Known only when all segments are known and same value; otherwise conflict, incomplete context, incomplete interval, or changed. For the known same-value case, intersect *actual resident physical supporting episode IDs* across all segments. If no single source covers all segments but known evidence exists over them, return explicit known_interval_requires_chain and no single-source admission; do not inject the value, assemble an unverified chain or substitute missing episode. If historical support is no longer resident, preserve logical knowledge status known_interval_not_resident but do not admit a source. Query and result are a scoped native version decision, no ordinary native default mutation.

[IA-RAG, EMNLP26](https://aclanthology.org/2026.findings-emnlp.817/) uses interval algebra and fuzzy boundaries; our model is narrower exact intervals, not a fuzzy tightening algorithm. [Temporal hyper-relational KGs](https://aclanthology.org/2024.findings-emnlp.20/) treat qualifiers as restrictions on fact validity, [TECQA](https://aclanthology.org/2026.acl-long.1361/) constructs evidence chains, and [TEMPO](https://aclanthology.org/2026.emnlp-main.291/) separates temporal evidence coverage from precision. Chain completion is intentionally not claimed. [VITA](https://arxiv.org/abs/2505.11803) is a learned temporal representation, and [ChronoExpert](https://aclanthology.org/2026.findings-emnlp.1823/) edits time slices through independent experts; neither implemented here.

## Actual independent audit
Fresh seeds743,751,757; 30 actual stores over 198 real learning ticks; 210 actual scoped DHT retrieval/PPR pairs; 72 actual Life ticks with 1,008 matched consumer comparisons (14 scenarios × 24 physical ticks ×3). Independent interval oracle reconstructs boundaries, exact acquired-time truncation, point qualifier decisions and resident ID intersection from actual native source receipts. Independent PPR reconstructs graph scores and candidate identity. All 210 graph cases and 1,008 consumer comparisons verified; original runtime owner restored per fixture.

| interval status | native graph comparisons | direct/PPR positive | consumer comparisons | actual positive votes |
|---|---:|---:|---:|---:|
| known |75|27/27|360|42|
| incomplete interval |45|0/0|216|0|
| incomplete context |30|0/0|144|0|
| conflict |30|0/0|144|0|
| known requires chain |15|0/0|72|0|
| changed |15|0/0|72|0|

135 non-single-source graph comparisons and 648 consumer comparisons yield zero positives. Separate actual evictions on each fixture: prior known→known_interval_not_resident after native source eviction, allowed IDs empty. Matching consumer votes never exceed native raw vote counts; no target or fact value injected. Known point/interval metadata is not proof of actual accessible memory. Only27/75 known graph queries and42/360 known consumer comparisons yield positive evidence; lower availability is essential to report, not a calibrated semantic precision or complete answer result. The consumer comparison is scoped on actual already-produced Life observations, not end-to-end live retrieval injection. No fuzzy relation extraction, no chain solving, no G3. Selective explicit integrity candidate, default off.

Source pin1dc9f6c1f6ffd9410d535d1c8b851a5dde82d57b7550783a3f0db6dc889ad899; [raw gzip](cam_phase82_native_interval_evidence_2026-12-28.json.gz) SHA a8b43a3e39c0b3401d8036198b465b22c94a23ca5da8bc765ab23f23cf44438a; [independent audit](cam_phase82_native_interval_evidence_audit_2026-12-28.json) SHA b8ee2023fde1e53542d5d3a7f5e305858fbbe2028b0d1219967437fa76e14d68.

G3_tested=false; release_permitted=false.

## Local gates
Focused 2 passed. Full CPU contract selection plus CAM tests: 3,418 passed, 8 skipped, 15 subtests (412.73 s). Separate NightLab/native generation selection: 1,007 passed (90.28 s), not additive.
