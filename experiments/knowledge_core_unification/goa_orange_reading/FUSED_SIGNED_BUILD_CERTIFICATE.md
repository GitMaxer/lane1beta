# R26 fused signed-nominal setup certificate

This is exactly the R25 actual request inventory and R24 native
stock-ratio transfer / R23/R22 refinement. Only the group pattern
build kernel changes. Same selected actual keys, source anchor
blocks, group/source order, normalized-score transfer proof,
source ratio maxima, raw quotient maxima, validity, metadata cap
and actual source/activation/role/phase pins.

For literal stock-FP32 d_a and D_a, valid D_a>1e-12, let
x=d_a/D_a be the mathematical quotient. FP64 division rounds
to fl64(x). All operands are exactly promoted FP32 values;
a nonzero quotient cannot underflow FP64 given the existing finite
source norm bound. Clip is 1-Lipschitz and saturated outside
[-1,1]. For |x|<=1, absolute FP64 division error <=u64.
For |x|>1, either the computed value also clips to ±1, or its
distance to the clipping boundary is <=2u64 by the relative
rounding bound. A uniform **4u64** is conservative for
|clip(fl64(x))-clip(x)|. The odd clipping function commutes with
an exact sign flip. Thus we need one nominal clipped ratio per
used block, not separate positive/negative interval endpoint
arrays. Invalid denominator groups are still flagged and use
existing R23 fallback; the ratio stored on an invalid row is
never a source-authorization statement.

Construct signed incidence matrix with exact FP64 entries
-1,0,+1 selecting the actual pattern's per-block signs. For
B<=6 used blocks, the signed nominal sum differs from the true
same-row clipped mathematical sum by at most 4u64*B plus
FP64 dot accumulation error gamma_(2B+4)(u64)*B (absolute
sum<=B), plus positive margin. It is a uniform error, so take
exact contiguous group maxima of computed sums first, then add
the outward total margin and convert to FP32 with one outward
ULP. This is safe even if cancellation makes the true joint sum
near zero or sign reverses. No independent maxima are falsely
attributed to one row. The old interval/binary incidence builder
remains available as reference. Independent longdouble
same-row stock-ratio oracle checks both.

Source ratio and |anchor quotient|max retain original outward
maxima, using in-place FP64 quotient/denominator buffers to avoid
unused row endpoint arrays. Validity same exact stock norm product.
Retained summary bytes identical; signed matrix padded MAC count
half of binary incidence. No query or source geometry cache.

Operation-byte audit: count explicit high-level array read/write
passes in both kernels, including denominator/cast/masks/where,
quotient/clip/abs/nextafter, source ratio, reductions, row matrix
input/assembly, incidence matrix, output and group maxima/encoding
copies. Reference per row/block312 B, fused210 B; row
assembly+input48 vs8 B per row/block. The actual metadata retained
and source anchor scan unchanged. Matrix output/reduction
16 B/row/pattern, group outputs/correction/encoding/freeze76
B/group/pattern, index/group meta overheads shared. Padded matrix
dimensions/MACs reported separately, no assertion about physical
BLAS caches or bus. For continuity the older logical proxy
(reference160 B/row/block plus row/score matrices; fused112 with
three removed FP64 intermediate read/write arrays) is separately
reported, not conflated with audited pass counts. Both numerical
proxies include conservative build/retained accounting; sampled
Python/NumPy working allocations and process CPU measured
independently, no RSS/energy claim.

Fused build can improve one setup bottleneck; it does not change
joint pattern eligibility, actual prior preflight cost or source
semantics. No broad default, no current source authority from
this numerical kernel. Benchmark compare identical actual
patterns (metadata digest) and source pins across old/fused,
strong prepared controls and real held data.
