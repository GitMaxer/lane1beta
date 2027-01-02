# N41 — independent phase arc, scoped atom and rational winding support audit

G81 source 47d1b9e8, G83 72a4f96b, G84 initial 55176d72.
Root corrections 9f48d22f (canonical phase/branch/interval) and
6b9b8e3f (immutable public scope configuration). Independent focused
suite **7/7 passed** on these exact corrected sources. No native
runtime/graph/source edits, no native ticks or execution claim.

## Circular phase and circle-box support

Use exact represented float→rational turns, integer/half-turn extrema
and closed interval endpoints, rather than stock circular-distance
formula. 5,004 per-plane independent extrema across D1/32/128/256,
48 random panels, mixed radius0/near-zero/half-turn and weights
1e-180…1e6. Repeat for independent addition/subtraction binding;
same conservative padded output. Include nextafter at negative
integers/quarters/zero/±1e6 bounded raw turns, source modulo before
cosine to avoid large-input trig reduction. No false support.

Independent closed unit-circle intersection with Cartesian quantized
boxes: derive candidate points analytically via sqrt(1-x²) / sqrt
(1-y²) and both query-direction extrema; evaluate query dot.
All 1,756 observed boxes at 1/2/4/8 bits with cardinal and adjacent
points/random bounded turns, independent exact-cell extrema and
actual observed cosine contained. Circle-box cache bounded 16,384.
Unknown phase with zero precision whole circle, positive precision
unknown/infinite/oversize input refuses. Exact radius/score bounds
remain detached and not source authority.

## Initial concrete branch false interval and correction

Original public PhaseBranches bare dataclass accepted
centers=[[1e16]], radii=[[0]], bits0, one branch. branch_resonance
with exact phase0 yielded [-1,-0.999999996] despite true wrapped
cosine +1 (addition of .5 lost at large float). Root 9f48d22f
enforces canonical bounded centers [0,1), matching finite shape,
branch int1..16/planes1..256, radius0..0.5, bits bounded, immutable
copied arrays. Malformed old counterexample now raises; other
uncanonical/over-cap/Boolean/NaN constructs reject. Canonical
internal remainder 1→0 handles negative nextafter near zero that
rounds to 1.0; exact phases also canonicalized. Invalid inverted,
NaN, infinite, out-of-range or Boolean ResonanceInterval now rejects.
Independent regressions pass.

## Scoped phase identity correlation

4,170 per-plane exact rational signed-expression extrema across
D1/32/128/256, 40 weighted products with six atoms, arbitrary signed
integer multiplicities and shared atom cancellation. Same observed
token reused through several expressions cancels uncertainty before
bounding; a shared fully unknown context cancels *only* its common
multiplicity, no reconstruction of individual phase. Distinct local
atom with identical label/coordinates retains full circular
uncertainty. Foreign scope/same basis, foreign basis, restated token/
expression refuse. Max atoms/expressions and multiplicity coefficient
16/total32, combined logical bit cap checked before output.

Initial G83 ordinary mutation scope.basis from 'a'→'b' permitted
new expression issued from old token and cross-label cancellation;
scope.max_atoms could also be raised after explicit constructor.
Root 6b9b8e3f public configuration immutable via read-only
properties, atom/expression must match exact scope basis and issued
object. Independent set attempts basis/planes/max_atoms/max_expressions
all reject; cap and same-atom cancellation remain exact. Private
Python memory manipulation is outside this contract.

## Rational winding union / lifted phase

Exhaust all 528 bounded m/n combinations (m=-16..16, n=1..16),
including negative/zero/integer/irreducible. Independent Fraction
oracle enumerates actual integer winding residues, not implementation
even-spaced branch formula; all exact extrema contained. Further
weighted multi-plane D32/128/256 extreme bounded turns, ratios
3/2,-16/15,0,16,-1/16. Wrapped half-power retains indistinguishable
.125/.625 branches, each possible; explicit actual lifted 1.25
observed phase selects .625 domain only. No hidden inferred lift.
Observed global dyadic index exactly agrees independent Fraction
floor and equal-width uniform code at bits0/1/4/8/12/16 over declared
signed winding range -2048..2048 with representable nextafter
boundaries. Independent lifted arithmetic support also covers
explicit detached ±1e6 domain and negative/large exponents. No
false bound or structural refusal issue on corrected source.

All observed phase/lift inputs are caller-declared mathematical
domains, not truthful external source observations by themselves.
Local atom identity is correlation within scope only, not native
owner or HKB provenance. Product independent branch union may be
larger than a correlated physical domain; conservativeness retained.
No native/semantic significance claimed.
