# CAM LXXXVIII: native full-prefix projected gradient sketch retention

## Mechanism
Earlier LXXIV kept an exact Gram objective on the currently retained union; the objective could look good locally but forget what was evicted. Keep an actual cumulative fixed rank16 CountSketch of pure local cross-entropy directions implied by each real historic native feature/raw logits: p=Sx, e=onehot(y)−softmax(z), T_n=Σ p_i e_iᵀ. This is the pure CE component at capture time, **not** the fork-augmented error used for the real projector write; actual writes use their unchanged native error. Independently audit both. Capture actual native read and full logits before actual write, update the cumulative sketch after an authenticated write. On a bounded union of m+1 retained candidates, D=PᵀE−(m/n)T. Choose victim j minimizing ||D−p_j e_jᵀ||² = ||D||²−2⟨D,p_j e_jᵀ⟩+||p_j||²||e_j||², deterministic earliest tick tie break. No full history operational; the sketch is a random projection of the capture-time CE geometry, no guarantee over a future projector or native language. Bound sketch capacity and explicitly account memory. Existing historical replay consumes actual retained features only, no target substitution.

[Google GCR](https://research.google/pubs/gcr-gradient-coreset-based-replay-buffer-selection-for-continual-learning/) matches past gradients at current model parameters; [CRAIG](https://proceedings.mlr.press/v119/mirzasoleiman20a.html) weighted submodular coresets, [Balles et al.](https://arxiv.org/abs/2203.14544) gradient matching across initialization distribution, and [Agrawal et al.](https://proceedings.mlr.press/v306/agrawal26a.html) domain-constrained LLM minibatch gradient matching motivate bounded selection, not equivalence to those algorithms or their guarantees. [Consistent submodular maximization](https://proceedings.mlr.press/v235/duetting24a.html) addresses bounded streaming changes. The present candidate is narrower and uses observed native local CE only.

## Actual independent audit
Fresh857/859/863, six equally exposed capture/replay arms full/delta/uniform/recent/online_gram/online_sketch, plus common no replay. 2,856 actual old learning ticks across arms,7,764 new learning,7,094 arm evaluation ticks. Identical ordinary old/new full normalized owner state except explicit bank and previously declared noncausal wall/cache stamps. 124 actual common old events per treatment, retained48 across seeds for each bounded arm, 76 independently reconstructed online eviction decisions per online policy. Same replay budget16 per seed/arm, actual 288 readout-only writes across six arms. Independent audit reconstructs exact current CE from observed raw native logits, exact actual fork-augmented native error and rounded W separately; verifies projected prefix hashes and candidate costs against direct rank-one formula, and exact bank and replay sources. Initial auditor incorrectly equated pure CE and fork-augmented errors, then corrected only offline audit (runtime/probe source unchanged); all raw actual source hashes and direction-specific checks pass.

| arm | retained events | capture pure CE objective | capture actual-error objective | post-new current-W objective | accounted retained owner bytes |
|---|---:|---:|---:|---:|---:|
| full (16 selected replay per seed) |124|193.621|441.850|140.393|423,850|
| delta |48|93.660|222.104|71.365|178,440|
| uniform |48|104.558|245.231|71.126|178,600|
| recent |48|45.912|87.141|32.989|179,808|
| retained-union Gram |48|168.837|410.434|133.510|177,504|
| full-prefix sketch |48|32.333|68.761|22.298|197,244|

Pure CE objective is offline **unprojected** capture-time geometry; actual-error objective uses captured fork-augmented error, post-new CE recomputed independently over full historical source log at common post-new W. In full control objective selects actual 16 error-replayed events per seed, not all124. Sketch reduces pure objective by80.85% and current-W objective by83.30% vs retained-union Gram (recent also strong). Raw retained feature bytes255,936→99,072 (−61.29%), but sketch retains extra projected feature/error factors and modestly larger owner bytes vs Gram (+11.12%). During each seed capture cumulative T3968B, projection map8256B, retained projected factor4032B at budget16; not total RSS or speed. The first two are transient scope memory.

| arm | conditional old/new/fresh (unconditional denominators72/102/66) | free correct old/new/fresh | both correct |
|---|---|---|---|
| no replay |46/58/31|6/7/0|0/1/0|
| full |48/56/33|8/6/1|0/0/0|
| delta |39/51/28|5/6/1|0/0/0|
| uniform |41/54/28|6/6/0|0/0/0|
| recent |45/52/32|5/3/1|0/0/0|
| retained-union Gram |49/56/34|7/4/2|0/0/0|
| prefix sketch |47/56/32|7/5/1|0/0/0|

Eventful denominators equal unconditional across all arms. Despite stronger offline objective (and some gains over simple retention), sketch does not outperform retained-union Gram or no replay in live aggregate; no replay retains one both-correct new pair, lost in all replay arms. Keep off. This is an objective/retention improvement with additional scope memory, not new language learning efficacy. No G3 or global learning claim.

Source pin bc8cc24979fdff2a529f8b10ef84658af26d66242ec3dfb86dbda71fc909014f; [raw gzip](cam_phase88_native_full_prefix_sketch_2026-12-28.json.gz) SHA e40149c0f293ff99f53cffb0556562cda0b9799d066abe359202b5349880175b; [independent audit](cam_phase88_native_full_prefix_sketch_audit_2026-12-28.json) SHA 18728ae5b9c97a05ae10789442721dd360cce0dce683d1790efdf107e0a17c11.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,425 passed, 8 skipped, 15 subtests (456.16 s). Separate NightLab/native generation selection: 1,007 passed (97.61 s), not additive.

G3_tested=false; release_permitted=false.
