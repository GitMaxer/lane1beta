# Stage72 — adaptive lexical correction residual is not superior to prototype

Fixed Stage64 known2293/2297 source dictionary and three native waves, reversible source morphology lookup, original GPT-2 BPE unchanged for all192 actual free observations. Prototype +.25 vs bounded prototype-minus-current-surface VSA +.25 and equal-norm rotated sham. Exact observed source residual hashes and realized norms matched residual/sham32/32 per seed, no heldout fitting or target IDs. Six complete guards, 12 exact owner restores, 1374 evaluation ticks, 2160 train ticks, 413 scored updates.

| seed | arm | available /16 | exact /16 | heldout exact /12 |
|---|---|---:|---:|---:|
|2293|prototype|16|14|10|
|2293|residual|16|14|10|
|2293|sham|12|10|10|
|2297|prototype|16|13|9|
|2297|residual|14|10|8|
|2297|sham|14|13|11|

Source recognition16/16 vs common-prefix12/16 both seeds, actual rule inverses qualified, but **native semantic transfer negative** for correction residual: equal first, worse second and weaker than equal-norm sham. Stage64 stock heldout8/12 and12/12 respectively, this experiment does not repair non-regression. Coverage, source residual shape and equal-norm boundedness alone insufficient. Keep exact reversible BPE source provenance, not generic residual/centroid defaults. No main modifications.
