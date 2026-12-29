# Wave 24 — native local mesh encoder trust budget and anchor projection

## Result: dose matters here; fixed old span protection is not sufficient

Nine actual native Ziwago checkpoint/writer replays, with the original protected native full-vocabulary W credit still active. The only modified mutation is the existing local `mesh_vector_encoder` update. Before new role registrations, observed mesh population rows from two qualified actual old lexical teacher prompts were collected transactionally and their finite nonzero row-span was calculated in FP64: rank 24 (seed194), 10 (193), 11 (192). The state clock and W are restored exactly. No held-out answer enters the direction guard.

| Seed | Actual writer | Before known off/factor | After known off/factor | Old lexical after | Relative old fixed-input map drift |
|---|---|---|---|---|---|
|194|full projected|4/6,4/6|1/6,1/6|4/6|1.04e-7|
|194|full norm-matched control|4/6,4/6|1/6,1/6|4/6|0.11783|
|194|adaptive ACh projection|4/6,4/6|1/6,1/6|4/6|0.02275|
|194|0.1 projected|4/6,4/6|5/6,4/6|6/6|9.96e-8|
|194|0.1 norm-only|4/6,4/6|5/6,4/6|6/6|0.01608|
|193|0.1 projected|3/6,3/6|4/6,5/6|6/6|9.40e-8|
|193|0.1 norm-only|3/6,3/6|4/6,5/6|6/6|0.01399|
|192 (nonshared suffix)|0.1 projected|3/6,3/6|2/6,2/6|4/6|1.06e-7|
|192 (nonshared suffix)|0.1 norm-only|3/6,3/6|2/6,2/6|4/6|0.01415|

All counts are actual complete byte response plus learned EOS, not owner retrieval accuracy. The paired small-cap arms had identical categorical outcomes, not identical live states. All 216/216 known source trials acquired the correct owner across before/after, while 0/180 negative queries acquired an owner or positive source head; negatives could still speak. Wave22 full mesh encoder writer freeze remains a strong causal localization in seed194, but not a general production setting.

- Full nullspace projection protects fixed-input map to rounding precision, yet role and old lexical performance still collapse in seed194. Actual matrix moves 0.188 Frobenius, versus 0.232 norm control.
- Reducing the local update norm to 10% limits actual matrix movement to roughly 0.023–0.032, recovers seed194 and improves seed193, while independent seed192 fails. The direction-specific projection adds no observed behavioral advantage at matched dose, despite much stronger fixed-input map protection.
- This points to a live-state / writer dose interaction, not merely erosion of a fixed old direction. It does not show that the native encoder must be permanently frozen or that 0.1 is globally optimal.
- ACh-driven alpha uses actual native modulators, but does not restore behavior. No production default, no query-label injection, no synthetic answer head.

Actual accounting: 16,920 physical ticks; 5,572 persistent training-clock ticks including 1,252 new role ticks and 1,296 actual role bank writer ticks; 805 SLL updates including 211 newly scored protected native W updates; 99 verified owner replay instances (not unique); 576 public calls and 72 teacher calls including replayed acquisition. 62 focused final tests (32 native + 30 local/native-receipt). CPU only. Raw archives are retained locally and SHA256-identified; publish only transparent extractor, aggregate, compact excerpt and checksums. Native source pin `4aa429014f4a06ddc96b5140081389e98d477b6b`.

Primary research motivation: [OWM](https://www.nature.com/articles/s42256-019-0080-x) and [GPM](https://arxiv.org/abs/2103.09762). The actual local writer, state recovery and matched controls are Ziwago-specific.
