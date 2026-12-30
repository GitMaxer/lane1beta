# Y50: exact compressed CA3 numeric bank from actual source charts
Actual observed final native CA3 numeric rows are highly structured:
role anchor → Q8 signed permutation or explicit conditional extra axis,
then zero/one/two native FP32 normalizations. In six previously
qualified actual Y24/Y34/Y36 owner archives, all 436 final actual pole
vectors can be reconstructed exactly from their original source chart
plus recorded represented normalization denominators. No approximation
or guessed missing data. 892 actual source writer receipts analyzed.
Store exact stable source key and digest, sparse 24D role anchor with
signed zeros, ordinal Q8 action, native FP32 scalar normalizers, and
pole/SDR SHA per row. For extra chart axes store exact represented
role vector (avoid cross-BLAS recomputation ambiguity). Unsupported
pole geometry falls back to original 64 FP32 bytes. Exact 2048D SDR
rows have ~99.1% zeros and 2–3 distinct nonzero bit patterns; encode
ordered uint16 physical indices plus exact shared value palette.
Preserves signed zeros, arbitrary finite values and original row order.
Little-endian format with digest validation, rejects truncation,
corruption, invalid index, key mismatch, trailing data.

| Actual archived owner | Rows | dense pole+SDR bytes | binary bytes incl source and row SHA |
|---|---:|---:|---:|
| Q10 frame10 3671 |110|929280|18549|
| Q10 reuse8 3671 |110|929280|16301|
| Q8 3319 |72|608256|11037|
| Q8 3343 |72|608256|11045|
| Q8 3719 benefit |36|304128|6579|
| Q8 3733 benefit |36|304128|6539|
| Total |436|3,683,328|70,050|

**98.098% reduction (52.58×)** of these two actual native numeric
arrays including chart/source metadata and per-row SHA. 414 chart
pole records, 22 explicit extra geometry records, zero raw fallback
in this cohort. Independent parser using separate Q8 reference,
scalar normalization arithmetic and raw sparse index reconstruction
recovered all 3,683,328 exact original numeric bytes, 436/436 rows and
21,800 exact detached query dot products. Five tests including raw
fallback, explicit geometry and signed zeros; original raw SHA
matches prior independent native audits.

Scope: exact archival/cold storage of actual observed pole and SDR
matrices only; salience, native traces, source registry, owner clocks,
optimizer and other matrices not encoded. This is NOT a 98% whole
organism memory or speed improvement. To use at runtime, maintain actual
source authority and owner/version currentness; existing dense retrieval
arithmetic should materialize byte-identical arrays or independently
qualify a sparse scorer. Do not equate exact numeric restoration with
authorization or active native knowledge retrieval.
No native default or main/shared activation.
