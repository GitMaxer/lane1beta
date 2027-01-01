# A32 · Certified compact angular shortlist, exact top-two re-score

Uniform circular quantization M=256/65536 levels. Per-plane angular
error ≤π/M, chord ≤2sin(π/(2M)); unit multi-plane vector has same upper
chord bound. Score error bounded by chord plus conservative 8*n*FP32
eps allowance under finite normal arithmetic. Any approximate candidate
below approx second−2ε−tol cannot be in exact top two. Re-score every
shortlisted candidate from current canonical source, independent of
observed target. Near ties or excessive union fall back to full exact
stream. This is a geometric score/rank certificate, never source authority.

Actual BPE full vocabulary 50,257 rows, three source owners9601..9603,
real UD role query banks 2/8/16. 1284 exact comparisons across widths
and bit depths, unique winner and margin parity, max score delta0,
no shortlist/near-tie fallback on panels; tie/fallback fixture tested.
8-bit code12,867,840B + canonical source2,141,352B; 16-bit code
26,255,872B incl LUT. For 512D dense FP32 scores table102,926,336B.
Additional approximate score matrix ~14.3MB for ~72 queries; temporary
buffers extra, not RSS. Median CPU speed vs exact lazy:
64D 8-bit2.60×,16-bit2.66×; 256D1.69×/1.68×;512D1.61×/1.69×.
Mean shortlist 8-bit4.42/5.82/8.57;16-bit2.02/2.05/2.09.
Memory/speed choice, no whole-runtime claim. Exact source required.
