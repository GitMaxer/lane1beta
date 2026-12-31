# M85 — физическая история открывает чувствительность полного Flat к M
Same actual small Flat2×128, seeds77101/77111, and independent raw HAPT teacher/physical TRAIN/held pairs as M78; only predeclared native history added. 8 authored source phrases ×8 actual ticks via compute_stimulus_vec64 (normal BPE cue/temporal projection) and full cortical step with learning disabled. 64 warm ticks each, 2029/1885 spikes, 29/30 eventful ticks; save and restore exact warmed snapshot and RNG for every arm. No artificial cue scale or direct Mesh/logit manipulation.
|Arm|cold distinct/8|warm distinct/8|warm spike Hamming seed1/2|
|---|---:|---:|---:|
|raw teacher|1|6|--|
|conditional bound|0|5|.000793/.000366|
|flat pair mean|1|6|.000854/.000244|
|fixed sham|0|7|.001160/.000580|
|recoding-aligned|0|5|.000793/.000366|
|target only|0|0|.001099/.000122|
|state only|1|2|.000793/.000122|
|stock|0|0|.000977/.000122|
2368 actual cortical evaluation ticks +128 warm ticks,12028 local branch ticks. First router equal in all paired queries; stock bypass and rollback exact. Warming rescues causal neural sensitivity to M without changing 64D cue, but conditional not consistently superior to flat or sham and fidelity can be tiny due sparse events. Not evidence of semantic output, no decoder read to answer. JSON M85_GOAL_WARM_FLAT_RESULTS.json.
