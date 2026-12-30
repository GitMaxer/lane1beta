# HDC55 — finite noncommuting matrix memory vs strong ordered MAP

Independent signed-permutation subgroup inspired by [GHRR](https://arxiv.org/abs/2405.09689), not continuous GHRR replication. Four independent seeds, 24 panels ×32 ×6=4608 verified decisions, no wrong pointer released. Exact left/right group multiplication, inverse and dense-matrix equality in tests; ordered MAP cyclic recurrence exact append/prepend/pop. Finite m4 group has exponent24: repeated24 of any symbol maps identically to group identity (demonstrated), run-length tagged atom repairs that counterexample, not universal injectivity. Same 8192 B trace all modes. Counts /128:

| Load/length | Ordered MAP | Commutative MAP | Matrix4 plain | Matrix4 run | Matrix8 plain | Matrix8 run |
|---|---:|---:|---:|---:|---:|---:|
|128/4|128|54|127|128|126|128|
|128/8|127|46|122|128|128|128|
|512/4|76|39|76|75|70|75|
|512/8|72|35|74|75|69|59|
|1024/4|47|20|40|30|50|42|
|1024/8|37|15|33|39|35|34|

As expected unpositioned commutative MAP confuses reversals. Ordered MAP and monomial matrix comparable but no consistent matrix improvement, severe load loses many. Book bytes (V128, actual representation): 65,536 packed MAP, matrix4 262,144, matrix8 131,072 (permutation and sign arrays not bitpacked; symbol cache additional). Query ms mean ~4.27 MAP expanded reference vs1.81 matrix4-run,1.03 matrix8-run; stronger HDC37 packed MAP exists and this isn't optimized baseline. No default or energy claim. Noncommutative ordered grammar may be useful for exact compositional operations, but not justified as storage replacement; continuous quaternion variant HDC56 next.
