# P105 — shared factorized inverse vs duplicated per-address read plans

Prior HKB ReadPlan stores one dense dual per target address; all-address
access repeats generation verification and allocates D×N dense coefficients
for N active coordinates. P104 guards content. Try shared page-level
Cholesky (packed lower triangle) of AᵀA, layout-only; compute AᵀM using
actual sign binding and Walsh-Hadamard basis from HKB, verify residual
and simplex before exposing fields. No answer cache, no stored unbound
values, no factual authority. Reuse an intact layout across M revisions;
changed layout, stale M, altered factor, or incoherent page refuse.
Compare full SVD, all cached per-address duals (exact tests), and shared
factor for all reads and one key separately, report cache bytes including
metadata, median CPU timing and max error on seeds 9791,9793,9803, widths
256/512, small and near qualified page capacity. Include optional SciPy
triangular solver if installed, explicit NumPy fallback. No per-tick claim
or new runtime activation. P105 tests geometry on actual HKB code via
synthetic source-qualified worlds; no raw private artifacts.
