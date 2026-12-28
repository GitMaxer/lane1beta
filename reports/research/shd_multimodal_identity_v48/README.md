# V48 — actual native multimodal identity disambiguates CA3 collisions, but jitter fails

02:10–02:13 UTC. New independent SHA-pinned SHD train sample
inventories excluding V39–41,V47. No label classification;
labels/speaker IDs only stratified selection. First trial stopped
on a sample exceeding 1.2s. Rerun retains explicit
duration-exclusion receipt (4 cropped events would have occurred;
no cropped stream presented); one no-eligible-event stream
recorded. Final measured experiment: 79,332 actual native local
ticks, 4,317,232 presented source events (channel-jitter rescales
encoded bin magnitudes, not new event counts). 160 actual receiver
DHT stored episodes and40 never-stored samples. Source baseline
132 local ticks, plus 120-bin source shifted by 12 silence bins
and same-time ±10% per-channel encoded jitter. Same native
causal observed bin matched post-shift, fresh source owner restored
each view. Actual native EC,DG,pre-completion CA3,context EMA
stored via native h.store_episode; no whole-organism language.
Native LSH and full exact vector scan use actual DHT receipt.
Exact CA3-group restriction uses actual stored bipolar codes,
never target ID. Compare fixed top-score gap .025 (exploratory,
not confidence). Single candidate accepted by this loose baseline.

Only 47/48 unique CA3 codes among80 stored residents per seed,
50/51 residents in collision groups. Results (stored n160,
novel n40 each view):
| view/arm | top1 | top5 | accepted correct / wrong | novel false accept |
|---|---:|---:|---:|---:|
|exact/CA3 only|95|158|59/0|16|
|exact/native LSH|160|160|160/0|16|
|exact/full multimodal|160|160|160/0|16|
|exact/group+full|160|160|160/0|15|
|onset shift/full multimodal|160|160|160/0|16|
|jitter/CA3 only|27|46|16/48|18|
|jitter/native LSH|28|45|19/43|18|
|jitter/full multimodal|35|58|26/42|16|
|jitter/group+full|29|41|22/39|16|

Multimodal proves identity disambiguation only for exact and onset
silence views. Jitter leaves exact CA3 group target in41/160;
full scores modestly better but many wrong/novel accepts. No
promotion into default. [Selective classification](https://arxiv.org/abs/1705.08500)
motivates independent threshold calibration next V49, not
a formal guarantee. One focused margin test. Native DHT current
receipt checked after queries; no runtime source changed.
