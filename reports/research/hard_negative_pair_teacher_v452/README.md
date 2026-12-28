# V452 Actual native controlled abstention teacher comparison

Actual native 64 training ticks, 88 teacher clocks, fixed source-only matched gate; compare 4 additional hard missing-pair negatives with 4 additional easy wrong-context negatives, equal physical acquisition budget. {'base': {'n': 12, 'ticks': 60, 'eventful': 12}, 'easy': {'n': 4, 'ticks': 20, 'eventful': 4}, 'hard': {'n': 4, 'ticks': 20, 'eventful': 4}}. No test prompt used in training; distinct missing pairs. No target injection or EOS mask. Eventlessness is not abstention.

|Arm|Group|n|Raw exact known|Immediate EOS|Eventless|Physical ticks|
|---|---|---:|---:|---:|---:|---:|
|easy_extra|exact|8|8|0|0|64|
|easy_extra|para|8|8|0|0|64|
|easy_extra|missing_pair|4|None|2|0|26|
|easy_extra|wrong_context|4|None|4|0|20|
|easy_extra|object_only|4|None|4|0|20|
|easy_extra|unknown_object|4|None|2|0|26|
|hard_missing_extra|exact|8|8|0|0|64|
|hard_missing_extra|para|8|8|0|0|64|
|hard_missing_extra|missing_pair|4|None|3|0|23|
|hard_missing_extra|wrong_context|4|None|4|0|20|
|hard_missing_extra|object_only|4|None|4|0|20|
|hard_missing_extra|unknown_object|4|None|2|0|26|

[Learning abstention EMNLP](https://aclanthology.org/2026.emnlp-main.243/) motivates independent negative and known controls; not a reproduction or general safety claim.

Machine-readable [summary](summary.json), [native receipts](raw.json). Research-only, no execution permission or default/native main change.
