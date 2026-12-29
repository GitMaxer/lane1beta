# CXLI — three physical observations, explicit distinct-source hypothesis

**Status:** default-off detached experiment. No early admission,
target injection, physical learning change, native release/G3/CUDA
qualification or general probability claim. The first-two and single
third baselines also consume three real ticks and act only at tick
three; this isolates evidence use, not the price of an extra read.

## Mathematical model

For actual raw observations x1,x2,x3 and resident anchor a_i,
E_ki=||x_k−a_i||², M=(x1+x2+x3)/3, W=Σ||x_k−M||².
E_same=min_i Σ_k E_ki = 3||M−a_i*||²+W.
E_distinct=min over assignments not all identical. If the three
independent minimum IDs disagree, their sum realizes the minimum;
otherwise the least cost one-view replacement by its runner-up
does. Independent audit instead enumerates every differing pair
of view assignments and minimizes remaining view independently.
This is exact, not a majority vote.

CXL raw support metrics extend to all three views: absolute centroid
residual over local nearest-anchor squared distance L, runner-up
ratio, maximum individual view residual/L, C=(E_distinct−E_same)/L,
and T=6||M−a_i*||²/W. For a fixed true anchor with IID isotropic
equal-variance Gaussian observation noise, T has an F(d,2d)
interpretation, not for a data-selected source under unknown
correlation, source change or gain. Exact clean duplicates may pass
strict absolute metrics; noisy zero-difference observations do not
provide residual noise evidence.

Trim candidate considers three possible two-view subsets. It
requires each eligible pair's joint gates plus actual third-view
absolute support/excess, vetoes a strong competing third resident,
and rejects mutually inconsistent admitted IDs. No unobserved
third view is fabricated. This is motivated by robust residual
estimators ([Rousseeuw, 1984](https://www.tandfonline.com/doi/abs/10.1080/01621459.1984.10477105))
and the [F-distribution](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3665.htm);
no claim of reproducing an estimator or formal test.

## Protocol

Fresh DEV2267/2269 and HELD2273/2281/2287, IID/cluster/mixed,
width/load32/32 and128/64, actual native stores1440; 12960 DEV
physical read ticks and145152 held ticks. DEV noise0,.35,.7,1.,1.3;
reserve extra1.6, repeated and .9-correlated coherent controls at
.7/1.3. Conflict groups include 2+1 known, known/unknown and
all-distinct; minority position rotates. Labels only evaluator.
Three matched physical reads per arm, no admission before last.
Stale group, invalid input, incomplete group and fourth tick
tested separately.

Single-third baseline calibrated on coherent DEV only. First-two
baseline additionally includes conflicts visible in first two
views (not a third it cannot use). All-three and trimmed must have
zero wrong known, unknown and all conflict admits. Initial trimmed
DEV grid without zero view cap produced no admissible candidate;
before any held read, added explicit zero cap as clean-only
fail-closed reference and reacquired DEV. No held tuning.
Locked grid results:

| Mode | DEV correct/2880 | Wrong/unknown | Conflict admissions/720 | Grid | Feasible |
|---|---:|---:|---:|---:|---:|
| Single third |1627|0/0|410|40|28|
| First two |2044|0/0|192|3200|1898|
| All three |1965|0/0|0|3200|1824|
| Trimmed |576|0/0|0|5184|1296|

Trimmed selected zero radius and zero view cap, effectively
clean exact matches only. Original nonzero cap grid is negative
evidence for the proposed robust trimming mechanism. All-three
locked radius1, ratio.5, C>=.5, view cap2, T<=3.

## Reserve results (5184 known /1296 unknown /1296 conflicts each)

| Mode | Correct | Wrong known | Unknown admitted | Conflicts admitted |
|---|---:|---:|---:|---:|
| Single third |2439|0|0|610|
| First two |3300|0|0|308|
| All three |3113|0|0|0|
| Trimmed |864|0|0|0|

All-three removes all 308 first-two conflicts, losing 187
correct (5.67%) versus first-two. This is a risk/coverage
improvement, not increased overall recognition. Repeat/correlated
conditions (1728 known per arm): single third482/475 correct;
all three, pair and trimmed abstain on all these noisy coherent
repeats. Zero wrong/unknown admits in these controls.

First cosine top wrong327 coherent independent cases; first-two
joint midpoint true198, three-view centroid true242 (44 more);
**zero admitted recoveries** for pair, all-three or trimmed,
one for third-only. Post-lock diagnosis of the 242 centroid-correct
cases: conflict margin failed241, view cap237, runner-up ratio227,
absolute radius203; only four failed solely conflict margin.
These are overlapping failure counts, not a held-derived rule.

## Hard paired control

Separate fresh owners2293/32 and2297/64, cluster and mixed,
192 native stores, 13824 matched actual reads. For each known
source, keep two actual majority observations bitwise identical
between a weak same-source third (noise1.3) and a nearby different
resident third (noise.35), with minority position rotated.
Independent majority, .9-common-noise majority, exact-repeat
majority. Different resident chosen as nearest raw anchor by
evaluator only. No new calibration.

| 192 same/192 conflict each | Weak same correct: independent/correlated/repeat | Conflict admitted: independent/correlated/repeat | Paired success |
|---|---|---|---|
| Single third |113/113/114|167/167/168|0/0/0|
| First two |93/35/35|58/0/0|35/35/35|
| All three |37/37/37|0/0/0|37/37/37|
| Trimmed |0/0/0|0/0/0|0/0/0|

Paired success means accepting the correct weak same-source case
and abstaining on its matched strong change. Zero wrong known.
All three demonstrates some differentiation rather than majority
agreement alone, but low coverage and no useful robust trimmed
policy. Neither mechanism merits default admission.

## Exact provenance and verification

Frozen runtime source SHA256:
74f9c59dd521e9c348c9e652fd332398ca48d68cb80713b206ea6b2e3a82ce99.
Uncompressed primary archive SHA256:
78d40b1625839e20c0cf047ded60ca76c94e12b2423d5e92cee507f5bcf166f8.
DEV checkpoint uncompressed SHA256:
d0446728ca88acc5ae0a35f5c8404df9d72b3e5c6c7b970c92301166e1e2d75c.
Hard archive is bound to the exact DEV checkpoint and policies.
Independent audit recomputes raw distances, exhaustive differing
pair hypothesis, actual source receipts, physical read/output
digests and every decision. Max residual primary4.55e−13,
hard1.14e−13. Primary gzip split into part00–02 without changing
stream; hard archive separate.

Next: additional views reveal rank information but not sufficient
source confidence for wrong-top recoveries. Instead of another
similar confidence transform, investigate diverse *training*
observations and local representational stability at fixed
physical write budget, versus repeated same-framing training.
Keep real source ownership, interference and retention guards.
Do not conflate inference views with training diversity or
parallel CA3 experiments.

13 focused/archival tests passed, including CXL and CXXXIX.
Full CPU/NightLab and GitHub CI checked separately.
