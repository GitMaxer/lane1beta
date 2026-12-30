# HDC64 — structured key dependence and exact address separation

432 complete panels, 104,256 full-vocabulary retrieval probes, 4 seeds × 3D × 2 noise × 2 load × 3 key models × 3 assignments. Whole canonical SHAKE exact path key vs role-product path vs near-correlated group key. Product rectangular parity exactly +1 (algebraic dependency), whole median agreement ~0.5; pairwise decorrelation does not prove joint independence. At nominal iid admission, aggregated across both noise budgets and four seeds:

| D | key | random values errors | repeated group values errors | checkerboard errors |
|---:|---|---:|---:|---:|
|512|whole|34/1344|24/1344|26/1344|
|512|product|27/1344|25/1344|17/1344|
|512|correlated|679/1344|0/1344|696/1344|
|1024|whole|43/2048|45/2048|31/2048|
|1024|product|41/2048|41/2048|31/2048|
|1024|correlated|1252/2048|0/2048|1189/2048|
|4096|whole|42/2048|38/2048|36/2048|
|4096|product|39/2048|48/2048|38/2048|
|4096|correlated|1576/2048|0/2048|1502/2048|

Whole hashing does not consistently improve against typed field product in these exact-address synthetic panels; correlated repeated same-group values are easy (also why a single favorable dataset misleads). Arbitrary different values within correlated groups fail. No formal probabilistic guarantee for deterministic SHAKE or product. Commitment checks returned zero wrong verified values but the exact known source/pointer receipt is supplied by fixture; missing pointer proof cannot be replaced by vector geometry. Unit tests exact ordered keys, revision/replace/retract and stale rollback; no semantic/generalization/native physiology. Preserve compositional source geometry for proposals, exact identity only with explicit source admission, not switch all paths to hash.
