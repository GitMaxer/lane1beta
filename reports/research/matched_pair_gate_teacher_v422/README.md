# V422 Actual native controlled abstention teacher comparison

Competing context/object actual native train 48 ticks, frozen source-only gate and physical eventless recovery extra1, separately acquired actual stock/matched teacher features and matched/stock raw free inference. Acquisition: {'stock': {'rows': 22, 'teacher_ticks': 66, 'negative_ticks': 50, 'negative_eventful': 10}, 'matched': {'rows': 22, 'teacher_ticks': 66, 'negative_ticks': 50, 'negative_eventful': 10}}. No target injection or EOS mask. Eventlessness is not abstention.

|Arm|Group|n|Raw exact known|Immediate EOS|Eventless|Physical ticks|
|---|---|---:|---:|---:|---:|---:|
|stock:stock|exact|6|5|0|0|48|
|stock:stock|para|6|5|0|0|48|
|stock:stock|missing_pair|2|None|0|0|16|
|stock:stock|wrong_context|3|None|3|0|15|
|stock:stock|object_only|3|None|3|0|15|
|stock:stock|unknown_object|3|None|0|0|24|
|stock:gated|exact|6|3|1|0|45|
|stock:gated|para|6|3|1|0|45|
|stock:gated|missing_pair|2|None|0|0|16|
|stock:gated|wrong_context|3|None|3|0|15|
|stock:gated|object_only|3|None|3|0|15|
|stock:gated|unknown_object|3|None|0|0|24|
|matched:stock|exact|6|1|0|0|48|
|matched:stock|para|6|1|0|0|48|
|matched:stock|missing_pair|2|None|0|0|16|
|matched:stock|wrong_context|3|None|0|0|24|
|matched:stock|object_only|3|None|0|0|24|
|matched:stock|unknown_object|3|None|0|0|24|
|matched:gated|exact|6|6|0|0|48|
|matched:gated|para|6|6|0|0|48|
|matched:gated|missing_pair|2|None|1|0|13|
|matched:gated|wrong_context|3|None|3|0|15|
|matched:gated|object_only|3|None|3|0|15|
|matched:gated|unknown_object|3|None|1|0|21|

[Learning abstention EMNLP](https://aclanthology.org/2026.emnlp-main.243/) motivates independent negative and known controls; not a reproduction or general safety claim.

Machine-readable [summary](summary.json), [native receipts](raw.json). Research-only, no execution permission or default/native main change.
