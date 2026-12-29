# Wave A11 | real text evidence-dose curve

Same exact public educational 20NG source and sanitization as A10, no raw posts/IDs in output. New heldout category rotations373/379/383 (same corpus, rotations not independently sourced datasets), 12 old*300 actual train docs +3 rare classes with nested 4/16/32/64 train docs each; validation disjoint from max64 support pool, known calibration uses additional labels. Separate2 unknown validation/3 unknown test classes. Official date split retained. Train-only shared frozen old IDF; at each dose LSA128 basis from actual old+rare training rows, fixed randomized SVD settings; no query facet or label. Group prior uses only observed old classes sharing provided taxonomy prefix, not learned hierarchy. Data license/provenance and privacy limitations A10 report. Exact A10 file dependency SHA8153460f; no native, generational or semantic role claims.

Mean rare macro F1 across 3 rotations:

| method | 4 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| lexical balanced logistic | .0006 | .0104 | .0712 | .1701 |
| lexical balanced SVM | .0006 | .0180 | .0744 | .1647 |
| lexical centroid | .0167 | .0649 | .1562 | .2694 |
| lexical conditional | .0150 | .0634 | .1556 | .2745 |
| lexical hybrid | .0018 | .0352 | .1357 | .2699 |
| LSA logistic | .0088 | .0591 | .1519 | .2455 |
| LSA SVM | .0094 | .0568 | .1302 | .2093 |
| LSA centroid | .0114 | .0545 | .1242 | .2196 |
| LSA conditional | .0143 | .0640 | .1364 | .2349 |
| LSA group prior | .0422 | .0718 | .1356 | .2369 |
| LSA hybrid | .0088 | .0591 | .1746 | .2591 |

Evidence dose matters. No observed universal useful four-shot result, not a statistically proven threshold. LSA group prior boosts raw rare top1 at4 from .0475 to .1560 and F1 .0143→.0422, but heterogeneous seed results (.1042/.0119/.0105 prior F1); old F1 .3696→.3656, unknown FA .1421→.1404. LSA improves rare linear ranking yet weakens old/global detection; at64 LSA logistic rare .2455 vs lexical .1701, known macro .3443 vs .3736; lexical conditional known .4046, old .4371, unknown FA .1211, coverage .3375. LSA group prior known .3312 at64, old .3548, unknown FA .1266. No dominance; lexical conditional robust absolute rare and quality gain at larger doses, not necessarily causal hierarchy.

At64 lexical hybrid rare .2699 vs base .1701, known .3936 vs .3736, prior accepted old decisions preserved (3961/4234 retained in both); unknown FA .1156→.1228, coverage .3101→.3303. 242 true/92 known-wrong/23 unknown rescues; validation enabled2/3. At32 132 true/51 known-wrong/9 unknown, enabled3/3; at16 45/14/1, enabled3/3. At4 2 true/9 known-wrong/0 unknown, enabled2/3: validation precision gate failed to transfer. LSA hybrid at64 38 true/12 known-wrong/5 unknown, enabled2/3. Do not select dose after heldout as universal minimum. Retention before models separately fit old-only; LSA old-only anchor count3958 vs lexical4234, incomparable denominators. LSA new fits basis each dose, no old coordinate exactness. At64 LSA logistic retains3273/3958 old vs lexical3961/4234; lexical conditional retains3596/4234. All accepted base decisions preserved by each corresponding hybrid.

Numeric payload under same8MiB: lexical .5245MB logistic/.5572MB conditional/1.0489MB hybrid; LSA4.2427/4.2436/4.2592MB including basis. At64 batch predict ~4.2ms logistic/7.8ms conditional/12.0ms hybrid, LSA31.8/31.9/33.9ms including per-test LSA transform, excluding shared hashing and IDF (hybrid summed constituent timing net shared transform, not separate fused dispatcher). 2/2 focused tests PASS,12 conditions, internal23.79s, external max sampled333900KiB RSS, one thread. Keep as distinct scientific evidence: compact semantic basis did not dominate strong lexical baseline, and calibrated scarce examples improve only with more support; no tuning on heldout.
