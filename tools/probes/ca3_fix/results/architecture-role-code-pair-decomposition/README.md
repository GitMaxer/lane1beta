# Stage122 — actual native role contrasts: pair bias vs contrast plus exact source collision

Post-hoc read-only audit of Stage120 and Stage121 native receipts; **zero additional native ticks or updates**. Both assignments and two fixed sources, 32 opposite-label pairs (8 each), 24 heldout pairs. Every pair available in actual first read. For two codes sorted by ID define d = score(high)−score(low). On the input whose correct answer is low/high, d_low/d_high. Pair center=(d_low+d_high)/2; correct halfcontrast=(d_high−d_low)/2. Strict pair content rank succeeds only if d_low<0<d_high. Positive contrast alone means the correct ordering between the *two inputs* is present, not that either full-vocabulary answer is correct. The scalar center diagnostic estimates one offset from two TRAIN pairs only; result is detached target-vs-alternate score comparison, not native generation or allowed output mask.

| seed/mapping | correct signed heldout contrast /6 | native two-code pair rank /6 | subtract TRAIN mean center (detached) /6 | heldout median center | median correct halfcontrast |
|---|---:|---:|---:|---:|---:|
|2391 original|4|0|0|+.27865|+.02305|
|2391 reversed|4|0|0|+.11782|+.02380|
|2393 original|3|0|1|+.16371|+.00222|
|2393 reversed|5|0|0|−.48565|+.01760|

16/24 correctly signed contrasts exist but all 24 fail actual pair target rank; one global TRAIN centering yields only 1/24 detached. In seed2391 both reversed labels retain the same 4/6 correctly ordered contrast pairs, and both fail the same two heldout paraphrase-last contrasts. Thus both excessive common center, AND order polarity/weak separation are relevant; simply canceling token bias misses the second cause. No heldout calibration.

## Collision localization
All32/32 opposing pairs have distinct ordered source BPE IDs yet identical raw query SHA and identical ordered CA3 pole list. Later chosen and transmitted query distinguish most pairs. In seed2393 A-0-0 training pair, both mappings have an exact collision all the way through chosen q, syntax, actual Mesh transmitted input, real decoder feature and code/EOS scores. The raw source is not text-identical; its event ordering/recipient identity differs. This is a deterministic representation loss within the observed same-owner native query, not wrong teacher STOP. At pinned flat.py:2245 compute_stimulus_vec64 uses ACh-weighted sum with weak positional weighting then temporal transmission; observed raw SHA is **after** transmission, so the analog stage vs temporal transmission must be separately instrumented. At flat.py:2469 _prepare_language_query bypasses ordered residual when len(poles)!=1, and this exact failed case has two selected poles and no residual call. No claim that every raw collision remains physically irrecoverable. Stage120 shows partial distinction recovered downstream on most pairs, but insufficient decoder credit. Stage121 is partly source-limited and code collapse follows the referent association.

## Prioritized next experiment
1. Measure actual pre-transmission analog, transmitted raw q, selected poles, actual decoder query; order-collision contrast with same input multiset. The source must retain actual role order independent of target ID.
2. Preregister source-only order/role innovation in **both genuine single- and multi-pole pathways**, matched neutral and swapped-role source controls, same physical train schedule, no forced pole or output label. Check exact collision removal on train and generalization to new source families; exact even when role order reverses. Compare physical first event and true teacher STOP.
3. Only after stable source contrast, qualify train-only decoder bias/contrast learning at matched dose, require heldout role-pair full content+EOS and non-regression. A single global offset is not a solution based on this audit.
