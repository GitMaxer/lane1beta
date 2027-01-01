# Y171 single full projection reuse on actual CPU FP32 wrapper reads
Two independent exact Y143 archives, full original W chain and
native uncompressed first score byte hashes, same Y161 source-only
codec choices, Y167 signed-zero exact bank. Actual 72 wrapper
base features and source rows, no new held-label or score fitting.
Duplicated computation vs reused candidate/explicit baseline
fallback: all72 selected read tensors and full50,257 FP32 scores
byte/value identical, certificate/allow decisions exact. On
3809 one actual nonexact candidate rejected and baseline scored;
do not silently accept the empirical matching winner.

| Seed | Baseline full matmuls | Reuse full matmuls | Accepted | Median duplicate ms | Median reuse ms |
|---|---:|---:|---:|---:|---:|
|3803|72|36|36/36|364.72|196.77|
|3809|72|37|35/36|422.12|211.18|

Five alternating CPU single-thread actual 36-query scoring
sequences each, precomputed actual W column norms. Score-and-
certificate component 1.85×/2.00×; no whole-model, native
new free speech or GPU speed claim. Three focused tests pass
accepted and rejected scoring, exact tie and nonfinite cases.
A later explicit native integration would need to reuse the
same actual selected score inside existing full ordered
read-only prediction; training paths, receipt and source
authority must remain untouched. No hook/default/main/shared.
