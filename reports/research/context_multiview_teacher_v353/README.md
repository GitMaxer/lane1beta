# V353 actual native context recovery and weighted teaching

Actual native 50,257-vocabulary raw free generation with fixed native query mode, extra physical recovery 1 only on eventless native mesh. 48 original physiology ticks, 84 actual positive teacher acquisition ticks and 50 independent negative acquisition ticks; 10 eventful negative sources explicitly labeled EOS only after observation. Additional train-only paraphrase captures 84 physical ticks, 12 eventful positions, fixed weight 0.5. Second distinct held-out paraphrase template. Not a hard EOS mask or target-assisted retrieval; exact source prompts are repeats, paraphrases are new surfaces of known facts. Novel/ambiguous truth defined by authored fact inventory; immediate EOS is abstention, any later EOS is not success.

|Arm/group|n|Raw exact known|Immediate EOS|Physical ticks|
|---|---:|---:|---:|---:|
|negative:exact|6|6|0|66|
|negative:para|6|4|0|66|
|negative:para2|6|1|4|42|
|negative:missing_pair|2|None|0|22|
|negative:wrong_context|3|None|3|15|
|negative:object_only|3|None|3|15|
|negative:unknown_object|3|None|1|27|
|augmented:exact|6|6|0|66|
|augmented:para|6|5|1|60|
|augmented:para2|6|2|3|48|
|augmented:missing_pair|2|None|0|22|
|augmented:wrong_context|3|None|3|15|
|augmented:object_only|3|None|3|15|
|augmented:unknown_object|3|None|1|27|

Failure to generalize negatives to missing pairs/unknown objects persists; paraphrase changes can lose known responses. No broad language or abstention safety. Sources: [Learning abstention, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.243/), [Training Negatives Still Matter, preprint](https://arxiv.org/abs/2610.26461).

Raw machine-readable receipts: [summary.json](summary.json), [raw.json](raw.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
