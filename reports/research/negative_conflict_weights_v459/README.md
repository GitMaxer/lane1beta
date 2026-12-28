# V459 Actual native controlled abstention teacher comparison

Actual 64 train, 88 teacher and 60 negative clocks, 12 eventful negatives. Fixed prior cosine overlap threshold/floor: {'max_cosine': [0.8689721284044956, 0.7900212890131175, 0.8379714087190249, 0.7832775261208381, 0.750283450895714, 0.8758386050970772, 0.9186916982037702, 0.8690964064796401, 0.8763806375353549, 0.8510859586347123, 0.8183433015297203, 0.8398929314173467], 'weights': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8317747161660687, 1.0, 1.0, 1.0, 1.0, 1.0], 'cutoff': 0.9, 'floor': 0.1, 'execution_permitted': False}; unit vs adaptive negative weight vs equal-total-negative-mass. No holdout-based tuning. No target injection or EOS mask. Eventlessness is not abstention.

|Arm|Group|n|Raw exact known|Immediate EOS|Eventless|Physical ticks|
|---|---|---:|---:|---:|---:|---:|
|unit|exact|4|4|0|not recorded|32|
|unit|para|4|4|0|not recorded|32|
|unit|wrong_context|4|None|2|not recorded|26|
|unit|object_only|4|None|4|not recorded|20|
|unit|unknown_object|4|None|1|not recorded|29|
|overlap|exact|4|4|0|not recorded|32|
|overlap|para|4|4|0|not recorded|32|
|overlap|wrong_context|4|None|2|not recorded|26|
|overlap|object_only|4|None|4|not recorded|20|
|overlap|unknown_object|4|None|1|not recorded|29|
|equal_mass|exact|4|4|0|not recorded|32|
|equal_mass|para|4|4|0|not recorded|32|
|equal_mass|wrong_context|4|None|2|not recorded|26|
|equal_mass|object_only|4|None|4|not recorded|20|
|equal_mass|unknown_object|4|None|1|not recorded|29|

[Learning abstention EMNLP](https://aclanthology.org/2026.emnlp-main.243/) motivates independent negative and known controls; not a reproduction or general safety claim.

Machine-readable [summary](summary.json), [native receipts](raw.json). Research-only, no execution permission or default/native main change.
