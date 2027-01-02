# R22 certificate: projected anchor and spherical source residual

Let a, q and p be the literal FP32 anchor cue, current cue and source
block values (not ideal normalized vectors). Let d_a be stock FP32
np.dot(a,p). The retained source norm32 is exactly stock FP32 norm;
P is a conservative outward FP64 upper norm of p. A and Q similarly
bound ||a||, ||q||. Under the existing R20 CPU FP32 arithmetic contract,
|d_a - a·p| <= E_a = gamma_(2D+4)(u32) A P + underflow allowance.
Likewise current stock dot differs from true q·p by E_q.

Choose a finite representable FP64 coefficient t from the current and
anchor vectors alone (nominal q·a / ||a||²). This t need not equal the
true projection coefficient. Define exact r=q−t a. Bound R >= ||r||
using the computed FP64 residual norm plus multiplication/subtraction
error, and L >= |r·a| from explicit outward dot and squared-norm
intervals. Let A2_lo, A2_hi bound true ||a||², and
D_lo=max(0, |d_a|−E_a), D_hi=|d_a|+E_a outward.

For a nondegenerate a, decompose p = p_perp + s a, with
s=(a·p)/||a||² and p_perp perpendicular to a. Then
||p_perp||²=||p||²−(a·p)²/||a||². A sound upper bound is
P_perp = sqrt(max(0, P²−D_lo²/A2_hi)) with the quotient rounded down
and subtraction/sqrt rounded up. Also |s| <= D_hi/A2_lo. Therefore

    q·p = t*(a·p) + r·p_perp + s*(r·a)
         <= t*d_a + |t|*E_a + R*P_perp + L*D_hi/A2_lo.

Add E_q for the current actual native FP32 dot. No orthogonality of
computed r is assumed; the leakage term preserves safety despite
roundoff in t. All products, additions, interval endpoints, lower
subtractions and quotient are directed outwards with nextafter.
Both actual FP32 values promote exactly to FP64; dot error uses
gamma_(2D+4)(u64) and outward norm products. Residual FP64
multiply/subtract norm error bounded by gamma_4(u64)*(Q+|t|A).
The existing R20 native FP32 underflow allowance is retained.

Reproduce the current stock norm32 product and zero cutoff exactly,
divide by that positive denominator with outward FP64 rounding and an
additional conservative FP32 division error bounded by the current
true-dot magnitude Q*P+E_q, then clip to [-1,1]. Zero denominators
produce the same stock zero. The procedure never uses old normalized
cosines, no approximated current score leaves the screen, and
current ZAP weights and timestamp/source receipts are untouched.

This formula is the raw-dot analog of a spherical-cap upper envelope.
It can remain tight near sign reversal where the chord distance is
large; t may be negative. A tiny/zero anchor norm or unsupported
projection coefficient/residual interval does not authorize an
orthogonal bound: use the independent verified R20 chord, with
fallback telemetry, and refuse if that ordinary certificate is also
unsafe. Two explicit modes evaluate orthogonal-only (when certified)
or min(orthogonal,chord). The latter never worsens the valid pointwise
chord bound, but costs an additional bound evaluation and source-local
array traffic. Source arrays retain exactly R20's 16 bytes per block
row plus the same actual anchor query. Additional FP64 query work
arrays and sampled working allocations are charged, no persistent basis.

The method is valid only for the existing verified CPU FP32 scorer
contract and finite norms <=1e6. It is not a GPU, arbitrary backend,
energy, physical spike or semantic-generation proof. Full source
currentness and actual per-request role/activation/phase guards are
unchanged; no cross-call source cache. The operator is an optional
experimental exact screen, not an automatic default.
