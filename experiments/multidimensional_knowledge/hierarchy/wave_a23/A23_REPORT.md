# A23 observed-label conditional dependencies and active acquisition, synthetic
Fresh independent synthetic seeds541/547, each60k unique sources, 6 axes3 explicitly paired parent/child roles, parent4 old+1 new, child6 old+1 new. Child distribution genuinely conditional on parent and hidden binary context, context relation shifts, hidden context weak/noisy generic mixed sensor observations, no supplied context at query. Parent/child pairing schema given, no edge mapping supplied. One old edge excluded A/B and forced heldout test/validation; 16 actual observed new labels per axis B, MNAR observed masks, old scaler frozen. Exact observed pair count correction/retraction: 384 each per seed (64/axis), finite B ledger own source rows with UID/expected value/byte row checks; five actual refusal controls, sampled untouched other-head bytes exact. Complete pair counts from actual jointly observed labels only, not inferred hidden context. 
Independent balanced LDA heads, conditional correction multiplies product by sqrt empirical likelihood ratio P(child|parent)/P(child), row support>=32, clipping .25–4 fixed, coherent pair argmax. Pair-joint balanced LDA from complete pairs only; global joint balanced LDA top128 complete 6-axis tuples with >=4 actual observations (2205/2295 used initial), support-limited, joint score also reports actual global argmax distinct from its marginals. Same observed masks, no query label/facet. Pair child admission confidence calibrated independently validation unknown-edge FA<=.15, absent support abstain, known pair membership actual complete observations only. No risk guarantee. 
| initial mean | flat independent | corrected conditional | pair-joint | global marginal |
|---|---:|---:|---:|---:|
| old axis accuracy | .9603 | .9604 | .9593 | .7957 |
| hidden-shift pair accuracy | .9071 | .8995 | .9314 | .4326 |
| heldout-edge pair accuracy | .8265 | .7625 | .5958 | .4582 |
| heldout unknown parent correct + child refused | .8155 | .7432 | .5425 | .3277 |
| heldout unknown pair false accept | .1355 | .1465 | .1300 | .1560 |
| new value recall | .8330 | .8273 | .2792 | 0 |
| new exact tuple (marginal-pair composition) | .5830 | .5773 | .1215 | 0 |
Explicit dependency correction from observed associations **harms unseen conflicting edge**; pair-joint improved hidden-shift pair accuracy but cannot represent an unsupported pair well, global complete-tuple classifier severely limited by fully labeled support despite all observed data allowed same masks. Hidden context matters, no semantics or causal permission from association.
Active fixed 4 rounds16/axis=384 queries per seed, identical 1024 missing candidate pool/axis. Endpoint reveals only selected actual label, no missing-target peeking. Dependency-breaking requires observed counterpart, ranks predicted independent vs observed-counterpart conditional distribution disagreement and expected rare pair evidence; other policies random/entropy. All spent full budget. 
| pooled two seeds after query | random | entropy | dependency-breaking |
|---|---:|---:|---:|
| actual paired endpoints /768 |482|438|768|
| actual newly observed new values /768 |160|218|755|
| flat new recall | .8898 | .9415 | .8930 |
| flat new exact tuple | .6358 | .6690 | .6448 |
| flat old same-arm retained |23007/23048|22920/23048|23017/23048|
| corrected conditional new recall | .8860 | .9356 | .8948 |
| corrected heldout pair accuracy | .7570 | .7357 | .7633 |
| flat heldout pair accuracy | .8222 | .8072 | .8260 |
| corrected heldout unknown parent + child refusal | .7418 | .7072 | .7475 |
| flat heldout unknown parent + child refusal | .8137 | .7940 | .8113 |
| pair-joint new recall | .4312 | .4779 | **.7233** |
| pair-joint new exact tuple | .2203 | .2500 | **.4572** |
Query dependency strategy remarkably enriches actual new discoveries without target leakage (seed541 373/384, seed547382/384), but entropy better independent-head new recall, likely diminishing returns and sample distribution (not causal proof); pair-joint gains substantially from actual joint annotations. Conditional association still damages independent heldout edge, no best method selected or heldout tuning. Exact initial and final independent replay counts local vs full all pair counts equal, max head weight delta5.3291e-14, all query untouched other-head bytes tested. Query time dependency .0368/.0560s vs entropy .0268/.0322s, random .0153/.0104s. Stats277656B + model heads, finite revocable B source/UID/current label ledger12640000B; bounded horizon, no infinite-history claim. 2/2 tests PASS,11.2442s one thread, internal RSS275736KiB/external sampled276188KiB, cap600. No actual corpus/native/deployment claim, no production/remote changes.
Durable A23_experiment_a23.py SHA256 6133223e84ed1d230566727eb759aa14be518dbd873f97bbeeca02feca7c0029, A23_test_a23.py SHA256 0ac5a38e52a5b71c742e6f347565f96c2cefd5bb979e02922bc4951e17db8b73, prereg A23_preregistration.md frozen, exact aggregate gzip/base64 A23_raw_waveA23.json.gz.b64 decompressed SHA256 1825864f21cb4b8b978be47b70e5c8cc1393cc92269f9e84be090ebd5c04abde. Read-back checked.
