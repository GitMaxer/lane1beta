# V52 — leaky causal gain recovery plus frozen selective identity guard

02:17–02:20 UTC. V50 causal peak modified to
m_t=max(alpha m_(t-1),x_t), same32 FP64 dynamic scalars and
fixed 1/256 ratio quantization. Compare alpha1 (nonleaky),
.8 (fast), .95 (slow), raw, no tuning on fresh data.
[Dynamic auditory gain adaptation](https://www.nature.com/articles/s41467-023-40477-6)
motivates adaptive time scale, not biological claim.
Two completely fresh public source sample panels disjoint from
V39–41,V47–50. 100 stored/40 novel sample IDs, 4 input modes,
400 actual native receiver DHT writes,221,760 actual source
native local ticks,11,825,784 underlying event presentations,
one duration exclusion before presentation. Same first causal
eligible source event bin>=30; gain switch at bin15 (at least
15 bin adaptation interval), constant gain and exact baseline
controls. No query refusal. V49 selective policy transferred
FROZEN (native/full agreement, floor .7, margin .2); no
recalibration for any gain arm.

| view/mode | stored top1/100 | selected correct/wrong with frozen guard | novel false/40 with guard | event input exact/base /140 |
|---|---:|---:|---:|---:|
|base all arms|100|100/0|0|140|
|constant raw|27|3/0|0|0|
|constant any channel|100|100/0|0|140|
|switch raw|25|3/0|0|0|
|switch cumulative|31|2/0|0|12|
|switch fast .8|100|100/0|0|140|
|switch slow .95|95|52/0|0|101|

Fast switched view entire normalized stream exact only16/140,
but event input at selected bin recovered140/140; history and
native modality retrieval still recovered on this panel. Without
frozen guard, fast switch novel false accepts17/40; guard
essential. Strong conditional evidence at this fixed early
switch, not zero-risk guarantee or arbitrary time-variable
gain robustness. All three normalized constant views exact
input140/140. Actual native physical trajectories, no weights
pretrained, no native activation. Three focused causal tests.
Need harder late switch, rapidly fluctuating gain and dropout
before any admission (V55); user workflow not altered.
