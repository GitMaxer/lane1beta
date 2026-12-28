# V460 Actual native controlled abstention teacher comparison

Actual 64 train, 88 teacher and 60 negative clocks, 12 eventful negatives. Fixed prior cosine overlap threshold/floor: {'max_cosine': [0.9103880404014377, 0.9085597759258381, 0.8377497516445329, 0.7683568773788385, 0.8284118626430144, 0.8389215566935473, 0.7807898650967504, 0.6900388155724879, 0.8629205752626733, 0.7794796718901671, 0.7767643307015983, 0.8151706444356907], 'weights': [0.9065076363870607, 0.9229620166674569, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 'cutoff': 0.9, 'floor': 0.1, 'execution_permitted': False}; unit vs adaptive negative weight vs equal-total-negative-mass. No holdout-based tuning. No target injection or EOS mask. Eventlessness is not abstention.

|Arm|Group|n|Raw exact known|Immediate EOS|Eventless|Physical ticks|
|---|---|---:|---:|---:|---:|---:|
|unit|exact|4|4|0|not recorded|32|
|unit|para|4|4|0|not recorded|32|
|unit|wrong_context|4|None|4|not recorded|20|
|unit|object_only|4|None|4|not recorded|20|
|unit|unknown_object|4|None|3|not recorded|23|
|overlap|exact|4|4|0|not recorded|32|
|overlap|para|4|4|0|not recorded|32|
|overlap|wrong_context|4|None|4|not recorded|20|
|overlap|object_only|4|None|4|not recorded|20|
|overlap|unknown_object|4|None|3|not recorded|23|
|equal_mass|exact|4|4|0|not recorded|32|
|equal_mass|para|4|4|0|not recorded|32|
|equal_mass|wrong_context|4|None|4|not recorded|20|
|equal_mass|object_only|4|None|4|not recorded|20|
|equal_mass|unknown_object|4|None|3|not recorded|23|

[Learning abstention EMNLP](https://aclanthology.org/2026.emnlp-main.243/) motivates independent negative and known controls; not a reproduction or general safety claim.

Machine-readable [summary](summary.json), [native receipts](raw.json). Research-only, no execution permission or default/native main change.
