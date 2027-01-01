# Y100: read-preserving survival/teacher Pareto candidates

Y99 survival-only interpolation improves teacher progress but
loses some same-source read gain. Instead, use the exact
relaxed all-rival feasible set with eps=.001/.01/.025/.05,
original native norm, and require q·v>=q·z_strict, where z_strict
is Y85 strict read-aligned baseline at the same actual W.
Teacher and current read source features x,q, actual native
CE error/gain unchanged. Generate nine fixed teacher/read
objective mixes using Y94 bounded dual trust search and include
strict baseline; intersect every pair straddling read-dot
threshold. Convex combinations preserve relaxed slabs/norm.
Choose greatest teacher dot from verified candidates. A finite
feasible candidate frontier, not a proof of global optimum.

Same exact Y85 current phase3 W reconstructed from 94 actual
updates, 36 current actual source probes, 18 actual historical
ONSET updates, 369 positive other-source trials. Each alternative
applied to independent FP32 native W clone; full 50,257 rivals.

| epsilon | Original .05 floor losses | New floor losses | Crossings | Current-read gain | Teacher gain | Mean norm ratio |
|---|---:|---:|---:|---:|---:|---:|
| .001 |45|0|0|12.2310|11.9166|.9995|
| .01 |44|0|0|12.2310|11.8256|.9995|
| .025 |40|0|0|12.2310|11.6502|.9996|
| .05 |0|0|0|12.2310|11.1967|1.0000|

.001 yields +6.43% same-teacher margin gain versus strict,
with unchanged summed current-read gain (difference ~1.1e-7),
no observed positive crossings and almost unchanged norm.
Original .05 floor clearance is not preserved; tiny relaxed
margin may not survive physiological drift at the next read.
This is an improved local candidate frontier, not evidence of
new live knowledge or retention. Two solver contract tests
PASS. Native Y86 strict read learning and matched stock outcome
first; then preregister a separately matched cohort if promising.
