# Y56: exact factorized gradient coreset; semantic objective still better
Inspired by the primary-source MIR, GSS, GCR, GEC and CoLLAs replay
research linked in PLAN. For actual native source credit D_i =
sum_p g_ip z_ip e_ip^T, derive Frobenius Gram
G_ij = sum_pq g_ip g_jq (z_ip·z_jq)(e_ip·e_jq).
This avoids dense gradient matrices; keep full-vocabulary error factors
and exact previous local ONSET+STOP values. Two actual source panels
Y36 seeds3719/3733, 72 local factors/owner, full50,257 vocab.
36×36 Gram 10,368B from ~29MB error factors + feature factors;
hypothetical dense 36 full FP64 parameter matrices 7.47GB/owner
(not whole organism saving; dense matrices never materialized).
Independent 2592 scalar direct Gram checks, max4.72e-16.
Fixed 12 lessons, balanced six per old context; greedy residual
min ||target gradient sum − selected sum||_F² using only Gram.
Compare target mean old or all current sources vs earlier actual
Y35 benefit/risk/random. Frozen semantic utility uses actual native
common-time archived candidate columns (not full-vocab margins).
Relative residual is squared norm divided by target squared norm.

| Seed | Method | Old relative residual | All relative residual | Frozen utility change |
|---|---|---:|---:|---:|
|3719|Core old|.0783|.5500|-3.86|
|3719|Core all|.0888|.4617|-15.86|
|3719|Benefit|.0978|.4583|-1.48|
|3719|Risk|.1247|.6201|-7.44|
|3719|Random|.1345|.6173|-16.96|
|3733|Core old|.0862|.4496|-22.44|
|3733|Core all|.0855|.3600|-23.06|
|3733|Benefit|.0833|.3532|-10.35|
|3733|Risk|.1786|.5202|-40.58|
|3733|Random|.1260|.4609|-28.17|

Benefit maintains higher semantic utility than both coreset modes
on both panels. 3733 old positive margins after core old9, core all7,
benefit13. Exact gradient representativeness alone is not sufficient.
Do not replace Y36 selection. Gram is a promising detached scalable
primitive for diversity/coverage constraints subject to actual utility
and native dose, not an accepted new policy. Two unit tests including
small dense oracle and lexical ties. No held selection or new runtime.
