# Y162 shared low-rank source correction storage with certified row fallback
Y146 mixed per-row int4/int8/FP16 source-only correction payload
75.9–77.0% smaller, all72 represented candidate winners certified.
Test whether actual correction vector bank has shared subspace
structure compressible without merging source identities. Use actual
Y145 joint calibrated corrections from both verified Y108 sources,
fit SVD ONLY to 36 source correction vectors. Predeclared ranks
0,2,4,8,12,16,24,36. Shared FP16 basis and source-specific FP16
coefficient rows, decode represented FP32; measured row L2 error
upper bound. For each row use factorized representation only if
source current full-vocab winner certificate passes and row bytes
are smaller than previously selected packed direct fallback.
Else retain exact previously certified Y146 selected codec.
Choose rank by smallest total payload ON SOURCE DATA ONLY,
including entire basis, coefficients, row error bound and direct
fallback payloads; do not choose from held outcomes. Verify both
actual owner panels all-vocab held winner parity/cert separately
for every rank, report observed failures and actual selected rank.
Authority/row and projector version still required; shared basis
does not grant authority or combine source identities. No new
native inference/learning/default or whole owner memory claim.
