# CAM LXXX: scaled native historical margin with frozen history-blind controls

## Causal question
LXVII found that actual fixed historical feature protection preserved old projector classification and modestly improved live counts on a small fixture. Is that mostly a smaller effective step, rather than actual history-dependent direction/timing selection? Test the unchanged historical guard on 4×256 native cortical fixture, top-k 2, compare history-aware and independent history-blind attenuations. No global trajectory guarantee, no real G3. [LPR, ICML24](https://proceedings.mlr.press/v235/yoo24a.html) separates optimizer geometry from effective learning-rate comparisons, [Hacohen and Tuytelaars, ICML25](https://proceedings.mlr.press/v267/hacohen25a.html) examine replay-example susceptibility, [Han et al., UAI23](https://proceedings.mlr.press/v216/han23a.html) analyze adaptive continual steps. These distinct algorithms are not implemented by this scalar guard. [Abbes et al., CoLLAs26](https://proceedings.mlr.press/v330/abbes26a.html) demonstrate gradient alignment/replay at Llama pretraining scale; numerical benefits are not transferable to CAM.

Native old observed feature x_i and correct old target margin m_i; selected margins constrained to at least max(0,m_i(start)-.10) during each actual rounded new CE projector write. Under fixed historical features, each target-vs-competitor gap is affine in a scalar step along the actual new native CE direction, permitting a conservative exact cap plus FP32 backtrack on actual rounded matrix. Random8, vulnerable8 and all originally positive (>1e-5) old rows compared to native. A nonnegative floor may permit an exact tie, which is not strict positive correct classification. Old live representations may themselves change.

New scope uses no old-bank features, lookup, target or future event count for gain selection: same native SGD CE and native gain scaled by a scalar locked on a disjoint development cohort. History-blind constant chosen as the ratio of summed actual rounded write norms of random8 vs native on dev811,813: norm sums .772014961/13.514080644, frozen constant .05712670964550115. Second control uses 40 actual dev random8 gain/native gain ratios, randomly shuffled with seed1737 and indexed by actual ordinal modulo 40. Shuffling breaks donor event identity association; neither control is fitted on fresh test. The donor hash authenticates the exact dataset/result and source, not a generalization guarantee. Each test arm has same restored old checkpoint and physical new-work clock; adaptive gains may induce different evaluation runtime ticks.

## Independent actual results
Dev 128 common old,232 matched learning ticks, independently verified before new experiment; no test tuning. Fresh test seeds821,823,827; old common194, six-arm matched new1,056 (176 per arm), 4,246 actual evaluation ticks plus336 common baseline. All 360 actual source-bound new CE events reconstructed independently including rounded W and exact source margins. History-blind offline historical evaluation happens only *after* scope exit. Same starting 40 strictly positive old rows across arms.

| arm | retained of 40 previously positive | all positive old rows at end | sum actual rounded write norm | actual nonzero writes | live conditional old / new / fresh |
|---|---:|---:|---:|---:|---|
| native |24|24|20.263755|60|20/10/20|
| random8 |36|41|1.360706|58|21/10/20|
| vulnerable8 |39|45|2.270704|60|22/10/19|
| all |39|40|.753518|60|20/10/19|
| blind constant |30|30|1.213337|60|20/10/20|
| blind shuffled |32|32|1.380181|60|20/10/20|

Unconditional conditional denominators old/new/fresh 72/30/66, eventful 66/28/61 identical aggregate and per-arm counts. Free cases 24/12/24, no free correct or both-correct in any arm. Fixed historical correctness at end can exceed the initial 40 because some previously incorrect rows become positive. All selected margin floors maintained, while a zero-floor tie explains 39/40 retained even in the all arm. This is native fixed-feature evidence, not proof of conserved learned representation or factual memory.

The random8 control and frozen shuffled blind differ only 1.43% in aggregate realized write norm (1.360706 vs 1.380181; 58 vs60 writes, not exact per-event matching). Random8 retains 36 vs32, four more old correctly classified rows, and correct end41 vs32. This supports a history-sensitive benefit *on the fixed historical projector objective* beyond the small total step norm, while most improvement versus native can also be associated with attenuation (blind shuffled24→32). Live conditional old only +1 vs blind, new/fresh equal, no free benefit. Vulnerable8 retains39 but applies substantially larger total norm, so its superiority is confounded by unequal write magnitudes. No claim random selects optimal old rows or generalizes. Keep all experimental controls off by default; evaluate longer histories, independent tasks, stronger norm-matched directional controls and actual G3 preflight before adoption.

Source pin34700def11bbabde526ec4f7eec639add5921445c481519b5cf242b672dacec2. Frozen dev raw SHA f2dec85a0f7967577ee19ca2377f979c873fd115aa6a37935d41ebd1ea2d9d27. [Dev gzip](cam_phase80_scaled_historical_margin_dev_2026-12-28.json.gz) SHA 8ec5cf5fe5ffa0ebf92236da74abfc43de878c5c7b267313266f9e2fb733a956; [test gzip](cam_phase80_scaled_historical_margin_test_2026-12-28.json.gz) SHA 8886f1131da380ed4449a6897961ea211357cc9df17b5466aa984314573cc69f; [independent audit](cam_phase80_scaled_historical_margin_audit_2026-12-28.json) SHA c83dbd309663016ebea79791cc029b4131d94bf29b02aa9a3059231998e1d14f.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,415 passed, 8 skipped, 15 subtests (465.63 s). Separate NightLab/native generation selection: 1,007 passed (95.54 s), not additive.
