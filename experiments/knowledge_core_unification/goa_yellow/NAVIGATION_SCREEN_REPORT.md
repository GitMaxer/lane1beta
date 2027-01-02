# Adaptive conservative threshold screening of external 64D cues

GOA-YELLOW detached, default-off. Actual HKB Ultimate immutable Map core SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.
No new geometry, learned identity, fact authority, HKB write or native execution.
Only owner-supplied candidate coordinates/zone and exact current HKB roles/slots.
Candidate-batch completeness means the **entire authorized batch** was scanned,
all distinct threshold-qualified subjects fit the output cap, and selected
typed slots were independently verified. Unknown active candidates, malformed
vectors, truncation, omitted tied subject, or incomplete slot closure cannot
claim complete; a source constraint never hides an actual functional clash.

## Conservative arithmetic

Use the actual legacy binary64 normalization h_i=x_i/hypot(x) with all
64 coordinates validated and converted, never a float16 approximation, assumed
unit vector or altered cue geometry. Define P as a deterministic cue-only
prefix (largest absolute actual normalized cue coordinates), T its complement.
Cauchy–Schwarz: dot(q,h) <= dot(q_P,h_P) + ||q_T|| sqrt(||h||² - ||h_P||²).
For normal finite binary64 candidate norm CPython 3.10+ documents hypot error
under 1 ulp ([official math docs](https://docs.python.org/3/library/math.html#math.hypot)).
Normal raw norm relative error <=2^-52; rounded coordinate division contributes
at most 2^-53 relative each plus negligible subnormal absolute error. Thus
actual rounded normalized candidate L2 squared <1+2^-46. Prefix square/product
rounding and fsum (including documented occasional double-round) bounded by a
much larger absolute guard E=2^-40 for width64 and normalized coordinates.
Compute prefix products and squared norms from actual rounded divisions.
Upper residual max(0,1+E - prefix_sq), outward tail norm
nextafter(hypot(q_T)+E,+inf), outward upper score
nextafter(prefix_dot + sqrt(residual)*tail_upper + E,+inf).
Guard dominates normalization/sum/scalar rounding, not a threshold tolerance.
Only strict upper < requested threshold permits rejection; near boundary, equal
score, all qualifying candidates, subnormal raw norm, subnormal cue, unsupported
runtime, negative threshold, and sparse cue use exact legacy fsum fallback.
Canonical product ordering preserved (zero cue products can be omitted exactly).
No rank-score replacement and no rejection of a tied subject based on rank.
Additionally an independently computed exact full-batch legacy scan verifies
all selected hits, exact scores, distinct qualified count, scanned count,
and completeness without using producer bounds or receipts. Actual immutable
HKB typed slot extraction/current verification and final owner/snapshot pin
follow. Any forged omitted candidate mismatches and refuses.

Meter charges conversion/validation, norm, divisions, products, sum passes,
prefix squared-product and sum, outward scalar bounds, cue sort/preflight,
pilot scheduling, ranking, candidate rows, existing extraction/current slot
verification and final pin. Caller construction is common, external geometry
production is not included. No FLOP/time/physical energy equivalence claimed.
Existing continuation benchmark-only adapter charges its original normalization
counter 3x on cue, 5x on candidate (unchanged actual algorithm + separate exact
batch verifier); all methods use equal total cap. Also run a private strongest
single exact scan control (sparse zero-coordinate product elision + current
slot verifier) **without independent second candidate-set rescan** as separate
legacy trust-policy comparison. It is not a public screened path or independent
candidate-set certificate.

## Adaptive work decision

Fixed prefix for sufficiently dense, positive-threshold cue only. Two bounded
opt-in pilots: first eight attempted normal-norm candidates, or eight evenly
spaced indices of the already authorized bounded candidate prefix (fixed by
length, no hidden label/data, preserve exact all-candidate membership). Use
actual metered scoring cost against exact same-coordinate arithmetic, then
disable screening for the rest of the query if observed net <=0. Charge pilot
and index order work. No changes to scores, owner, identity or HKB content,
nor quality proxy. Distributed pilot avoids late useful candidates being
misrepresented by early ties; still not robust to arbitrary adversarial
ordering, never automatically default-on.

## Fresh actual panel

65 actual immutable Maps / 13 families (dense rotations, medium threshold,
sparse cue, near ties, equal cue, negative/large qualified set, subnormal
candidate, unknown active candidate, source-filtered conflict, mixed zone,
crowded positive, near-boundary negative, subnormal cue); 64/128/256 candidates
plus bounded duplicates where possible. 4,290 matched cap/operator trials,
65/65 each fixed/adaptive/distributed exact full alternative parity, existing
continuation exact alternatives65/65, zero false definitive/over-cap.
Fixed screen 4,639 strict rejected rows and1,377 exact fallbacks; distributed
pilot same4,639 strict rejections and169 fallbacks. Six dedicated tests,
33 combined extraction tests; 1,200 adjacent threshold arithmetic comparisons
across 400 large dynamic-range random vectors; forged omission rejected;
stale owner/revision, zero/overflow norm, seed/candidate caps and source
conflict tests. Scores/identities not authoritative facts.

| unrestricted control | complete batch+slot closure | median total work |
|---|---:|---:|
| exact + independent full candidate replay |50/65|82,920|
| fixed screen + same replay |50/65|70,906|
| sequential eight-item pilot + same replay |50/65|70,922|
| evenly spaced eight-item pilot + same replay |50/65|71,194|
| original continuation + corrected coordinate meter + same replay |50/65|83,251|
| private single exact scan, no independent candidate replay |50/65|41,381|

Fifteen inherently incomplete (unknown or >16 qualifying distinct subjects)
remain incomplete. Complete is bounded coverage, not factual disambiguation.
At cap72,000 fixed/distributed31 vs exact24 vs continuation22/65; cap80,000
fixed/distributed37 vs24 vs22; cap98,304 fixed39 vs exact/distributed41;
cap150,000 fixed/distributed46 vs exact42 vs continuation41. At196,608 fixed49
vs exact/distributed50 and continuation50. Negative/unknown full batch policy
is not weakened.

| requested candidate scale | exact double | fixed screen | distributed pilot | exact single |
|---|---:|---:|---:|---:|
| 64 |42,223|37,509|37,606|21,158|
| 128 |83,311|73,097|73,258|41,702|
| 256 |164,838|143,500|143,788|82,467|

Dense median83,311 ->71,421 (-14.27%); sparse/subnormal cue parity, no benefit
from screening bypass. Crowded fixed86,281 ->105,927 (+22.8%), distributed
88,180 (+2.2%); boundary fixed83,311 ->102,957 (+23.6%), distributed85,210
(+2.3%). Near ties sequential pilot prematurely disabled (84,294 vs exact
83,372), distributed restored77,387 (fixed77,226). Overall fixed14.49% and
distributed14.14% reduction **only under same mandatory independent full
candidate replay**. Exact single with current slot verifier costs41,381;
screen+independent does NOT beat this strong one-shot trust-policy baseline
(71,194, +72.0%). Full norm and independent replay erase broad advantage.
Do not activate default. Retain optional screened mode only where independent
candidate-set certification is required and batch rejection rate is high.
Distributed pilot reduces crowded fallback penalty without claiming universal
gain. No native time/energy or statistical generalization claim.

Reproduce benchmark_navigation_screen --hkb-core pinned external file --json
output. Test fixture is synthetic owner navigation using actual HKB Map,
never copied global geometry.
