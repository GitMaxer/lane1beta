# V346 actual native context recovery and weighted teaching

Actual native 50,257-vocabulary raw free generation with fixed consistent query mode, extra physical recovery 1 only on eventless native mesh. 48 original physiology ticks, 66 actual positive teacher acquisition ticks and 50 independent negative acquisition ticks; 10 eventful negative sources explicitly labeled EOS only after observation. Not a hard EOS mask or target-assisted retrieval; exact source prompts are repeats, paraphrases are new surfaces of known facts. Novel/ambiguous truth defined by authored fact inventory; immediate EOS is abstention, any later EOS is not success.

|Arm/group|n|Raw exact known|Immediate EOS|Physical ticks|
|---|---:|---:|---:|---:|
|positive:exact|6|6|0|48|
|positive:para|6|3|0|48|
|positive:missing_pair|2|None|0|16|
|positive:wrong_context|3|None|0|24|
|positive:object_only|3|None|0|24|
|positive:unknown_object|3|None|0|24|
|negative:exact|6|6|0|48|
|negative:para|6|1|4|36|
|negative:missing_pair|2|None|0|16|
|negative:wrong_context|3|None|2|18|
|negative:object_only|3|None|3|15|
|negative:unknown_object|3|None|0|24|

Failure to generalize negatives to missing pairs/unknown objects persists; paraphrase changes can lose known responses. No broad language or abstention safety. Sources: [Learning abstention, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.243/), [Training Negatives Still Matter, preprint](https://arxiv.org/abs/2610.26461).

Raw machine-readable receipts: [summary.json](summary.json), [raw.json](raw.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
