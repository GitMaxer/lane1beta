# M69 — SICK source-family disjoint generalization
[Marelli et al.](https://aclanthology.org/L14-1314/), mirror/pin/license M67. Official evaluation shares generated sentence instances, so new research split by connected components of original source texts, generated variants and pair edges. 602 components, largest1996 pairs reserved FIT; remaining randomized group assignment. No exact original or generated text overlap across TRAIN/CAL/HELD. This is not official benchmark. Two independent group splits, same 64D training and controls.

Seed69101: {'TEST': 2458, 'TRAIN': 5901, 'TRIAL': 1481}; original/generated overlap 0.

Seed69111: {'TEST': 2471, 'TRAIN': 5883, 'TRIAL': 1486}; original/generated overlap 0.

|arm|held Pearson seed1/2|MSE seed1/2|
|---|---:|---:|
|learned|0.6318/0.6520|0.5223/0.5610|
|lexical_random|0.5099/0.5247|0.6461/0.7008|
|native|0.3553/0.3969|0.7674/0.8137|
|shuffled_label|0.5231/0.5009|0.6402/0.7224|

Independent source-family evaluation, not proof of physical grounding/entailment. Source texts and trained weights not published. JSON M69_SICK_COMPONENT_PRIOR.json.
