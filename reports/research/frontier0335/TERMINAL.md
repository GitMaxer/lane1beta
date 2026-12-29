# Exploratory ablation · Terminal teaching

Designed after the corrected episode run for seed 1909 gave the correct
first word on every two-word request but stopped immediately afterwards.
This follow-up cannot change the earlier decisions. The original controller
reuses the second word direction for both its own target and the teacher
EOS that follows. Test whether this competition contributes to premature
termination.

Repeat seeds 1907–1909 with the identical ten teaching waves and the same
snapshot. During teaching only, transmit the neutral direction at position
two (zero based), preserving norm. This affects nine calls per wave,
90 per instance. Count missing training events separately by position.
Keep both earlier positions and the entire free generator unchanged.
In particular, at inference the second phase still repeats if a third
decision occurs. This isolates a change in teaching and can also create a
train–inference mismatch. Report budget failures even when both words
are correct.

Retain raw and assisted lexical checks, assisted recheck, and stock and
bound trials on the same 18 ordinary, silent and double requests used for
the original triples. Each run has 162 scored records and two independent
verification repeats. Compare with the corresponding original instance
by seed, cue, context and request. Independent retraining does not ensure
bitwise equal initial states. Count exact double responses, correct first
two IDs without EOS, lost ordinary and silence successes and all three
responses correct. A teaching benefit requires strictly more exact doubles
on at least two seeds, no fewer on the third and no loss of any previously
correct ordinary or silent response. No tuning or installation decision.
