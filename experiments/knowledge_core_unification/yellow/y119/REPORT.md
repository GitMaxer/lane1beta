# Y119: source-specific population gain forecast separates representation and learning

Y47/Y64/Y110 show fixed source-qualified population gain can
improve native refusal but not uniformly known acquisition.
Test whether a per-source choice between known fixed operators
0/.25/.5/1 could help at actual current W, using training
source history only. Exact Y85 known3847 slab phase3 W
reconstructed from94 actual updates, 36 current actual
training source-only probe vectors, 18 historical actual
ONSET teacher features and same-source targets. At each
candidate apply exact FP32 diagonal P_alpha on coordinates
384:512 of own teacher and own current read. Recompute
current teacher logits and original CE at actual W (not
reuse historical error under altered forward map), retain
historical actual gain only for clone forecast. Current
other source probes unchanged, all positive full-vocab
other margins protected with Y85 teacher/read trust. Apply
independent native FP32 W clone; no live update or inference
gain policy. Distinguish immediate source-map effect from
learning-only increment.

| Gain | Positive final own reads/18 | Sum final margin | Immediate map change | Incremental read gain | Other old floor losses/crosses |
|---|---:|---:|---:|---:|---:|
|0|16|11.3200|+3.9700|9.5245|0/0|
|.25|16|10.6774|+3.1991|9.6529|0/0|
|.5|17|10.3749|+2.3877|10.1618|0/0|
|1|16|10.0189|0|12.1935|0/0|
|Pick greatest final source margin |17|12.8929|+4.2812|10.7862|0/0|

Adaptive choices 7 zero,1 .25,1 .5,9 one (fixed tie preference
gain1). Sum final +13.9% versus best fixed zero, but incremental
learning gain LOWER than stock and same positive count as .5.
All18 retain originally positive own margin under all variants;
max observed selected actual rounded discrepancy1.196e-7.
If require both post-step source margin and own incremental
learning gain not below stock, all18 select stock1. Thus
adaptive final margin improvement is largely immediate
representation-map effect, not demonstrated better learning.
No activation or source-conditioned gain policy selected;
future native evaluation must separate mapped pre-learning
baseline from actual acquisition and retain source authority.
Current Y117 physical read refresh remains higher priority.
