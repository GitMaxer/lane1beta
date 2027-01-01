# Y99: survival-only exact segment, no positive margin crossings

Y97 allowed known margin crossings under debt tolerance. Instead,
for all currently positive other-source read margins, keep
f_i=min(m_i(before), epsilon), sweep epsilon=.001/.01/.025/.05,
and maximize native interpolation coefficient t on fixed segment
from strict read-aligned z to native x. Every actual target-rival
difference affine in t; exact bound is min_i,r where its slope
is negative of (gap_at_z - f_i)/(-slope). Conservative segment
interior rounding and independent actual FP32 local update
verification. Origin/segment norm bounded by original native
norm. No inference override, no held labels, no native training.

Same Y85 actual current W, 36 actual current source probes,
18 historical actual ONSET errors, 369 positive other-source
trials. Full 50,257 rivals independently scored on FP32 clones.

| epsilon | Original .05 floor losses | New floor losses | Crossings | Read gain | Teacher gain | Mean native cosine |
|---|---:|---:|---:|---:|---:|---:|
| .001 |42|0|0|11.8421|11.7171|.9072|
| .01 |42|0|0|11.9127|11.6224|.8982|
| .025 |39|0|0|12.0313|11.4635|.8810|
| .05 |0|0|0|12.2291|11.1986|.8470|
| Y85 strict baseline |0|0|0|12.2310|11.1967|.8467|

.001 yields +4.65% teacher margin gain and higher native
cosine while keeping 96.82% strict read gain, no observed
positive crossings. It gives up larger .05 floor clearance
and cannot establish retained future speech. Exact direction
interpolation norm decreases to .9763 original mean, so
same-norm control needed for prospective live tests.
Three tests incl hidden-rival switch. No live/default claim;
native Y86 result first. Direct relaxed feasible set can improve
the frontier beyond a segment, test separately.
