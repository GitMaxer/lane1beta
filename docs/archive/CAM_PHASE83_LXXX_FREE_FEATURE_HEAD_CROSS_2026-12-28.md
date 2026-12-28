# CAM LXXXIII: exact LXXX native free-prefix feature/readout crossing

## Question and exact source
LXXX's historical fixed-feature guard preserved stored projector margins more than near norm-matched shuffled history-blind control, but free generation remained zero. Locate the failure boundary using actual free-prefix observations. No new runtime module or live head swap. Re-execute LXXX exact source commit bbd4f9ca3a80733e9edfa107fa00aba8c680e1dc in an isolated local copy; runtime package SHA34700def11bbabde526ec4f7eec639add5921445c481519b5cf242b672dacec2. Reuse disjoint frozen dev donor and same fresh LXXX test fixtures821,823,827; this is a paired diagnostic replication of the **same** cohort, not a new heldout confirmation. Independent audit matches all nine final projector W digests *and 72 individual free case outputs/completion flags* to previously archived LXXX results, plus exact starting W. Recompute native original logits for every captured distribution (including eventless) from the exact observed feature and W; no labels or readout weights enter ordinary generation.

For each declared canonical old position, score only if actually reached on the exact native legal prefix and eventful. Unreached, divergent prefix and eventless remain missing separately. For common observed prefix positions cross pre/post x0,x1 and W0,W1 offline. Verify exact FP32 original diagonals and compute full-vocabulary rank (token-order tie break). Fix competitor using highest pre-training non-target logit, before observing post-state. For one fixed pair t versus foil f, double precision w=(W_t−W_f), margin change exactly decomposes algebraically into representation w0·(x1−x0), readout (w1−w0)·x0, interaction (w1−w0)·(x1−x0). Offline real-vector contrast, not an additive theorem about the changing max competitor or rounded native margin; no causal claim about what would happen if a decoder were swapped live. Inspired by LII paired drift alignment, [representational drift](https://arxiv.org/abs/2608.16141) and [LPR](https://proceedings.mlr.press/v235/yoo24a.html), separate feature changes from readout changes and availability.

## Actual independent audit
4×256 native cortical fixture, 194 common learning ticks,528 matched new ticks for the three diagnostic arms, 451 free-observation/settle ticks (144 before +307 post). 110 actual physical decision distributions; exact complete runtime restore. Per arm 72 declared old positions, 24 old cases. Before all arms:35 scored,36 not reached,1 eventless,0 prefix diverged; after native and blind 24 scored/48 not reached, random8 26/46, no eventless/diverged. Free correct before and after **0/24** in all arms. All post-scored positions have a matching before observation. Common strict intersection across all three controls:24, compare identical case-position keys.

Top1 matrices: rows head W0,W1; columns feature x0,x1 (number of rank1 matches). Per-arm matched intersection 24/26/24, and common intersection is 24 each; random8 matrix unchanged after common restriction (extra two positions are not rank1).
| control | matrix on common 24 | both heads fail on x1 | old head wins x1 while new head fails (all paired) |
|---|---|---:|---:|
| native |[[10,4],[0,0]]|20/24|4/24|
| random8 |[[10,3],[4,2]]|21/24|1/26|
| blind shuffled |[[10,3],[2,0]]|21/24|3/24|

Average fixed foil margin decomposition on each arm's own paired rows:
| control | representation | readout | interaction | sum delta |
|---|---:|---:|---:|---:|
| native |−.07486|−1.00373|−.13200|−1.21058|
| random8 |−.13425|+.03981|+.00218|−.09226|
| blind shuffled |−.07725|−.05307|−.00561|−.13593|

A substantial native readout change degrades retained fixed-foil contrast (native −1.00373 vs random +.03981, different paired coverage disclosed); random8 keeps two correct post-state ranks in the common 24 vs zero blind/native. Yet 20–21/24 newly observed features fail under both old and new heads, and 46–48/72 declared positions are not even reached post-learning; retaining the readout alone is unlikely to suffice. This is diagnostic localization, not a causal demonstration that upstream state or early termination alone causes failure. Target/legal prefix still fails broadly and no free completion improvement, so no additional margin constraint promotion. Next target actual physical onset, source availability, or early EOS behavior on matched legal free prefixes, then evaluate heldout. No G3 or CUDA.

Reproduction: from isolated exact LXXX source, put root and tests on PYTHONPATH; execute cam_feature_head_cross.py with --donor /path/to/decoded_dev.json --out /path/to/capture.json. Developer-only test fixture and previously generated local donor, no user checkpoint. Audit cam_feature_head_cross_audit.py with --input capture.json --reference /path/to/cam_phase80_scaled_historical_margin_test_2026-12-28.json.gz --out audit.json.

[Raw capture gzip](cam_phase83_lxxx_free_feature_head_cross_2026-12-28.json.gz) SHA e6b95bae1ab4b9358aa45a74e0bde48b3ee5d55185680cf9cd75f5efe6f5b9e7; [independent audit](cam_phase83_lxxx_free_feature_head_cross_audit_2026-12-28.json) SHA 89805927902e87952f9477533308beca526a226a74a28c45412225ad63dcc121.

G3_tested=false; release_permitted=false.

## Local gates and source distinction
Actual observations are the detached exact LXXX runtime pin, whose full local gates were 3,415 CPU passed (8 skipped,15 subtests) and 1,007 separate NightLab. The current research branch receives only probes and documentation. Current package LXXXII same-runtime gates 3,418 CPU passed (8 skipped,15 subtests) and 1,007 NightLab; no new runtime change, prior full counts reused. Both added Python files compiled, and independent audit rerun under current package from the archived LXXX reference, byte-identical result to isolated audit. No test count increase claimed.
