# Y165 bounded incremental protected span
The Y158 orthogonal residual currently does a dense SVD of the
same source ONSET rows plus append-only observed teacher rows on
every real STOP event. Cache a per-owner exact immutable source
basis and append only measured teacher features, two-pass
reorthogonalization. Reject a changed source, non-prefix teacher
history, non-finite data, near-rank ambiguity or failed protected
row residual; fallback independent dense SVD. No authority cache.
Actual published Y136/Y150 32 STOP original directions and
witness rows, verify prior exact chain hash, rank, residual dot,
FP32 direction bytes, conservative actual row protection. Benchmark
the projection component only against repeated SVD (same CPU/BLAS,
same known witness sequences, multiple interleaved repetitions).
Do not claim overall runtime or equivalent native trajectory.
