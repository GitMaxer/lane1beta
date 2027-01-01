# Y162 shared factor storage: direct mixed precision wins this cohort
Two actual source correction banks from Y145/146, full exact actual
native W and original source-only codec certificates. SVD fit solely
on source correction vectors; ranks 0,2,4,8,12,16,24,36, FP16 shared
basis and source coefficient rows, per-row direct packed fallback.
Smallest certified total payload selected on source data before
any held read. All tested hybrid ranks preserve all72 observed held
winner certificates; however positive-rank storage costs more or
equals direct mixed baseline.

| Rank | 3803 bytes / factor rows | 3809 bytes / factor rows |
|---|---:|---:|
| Direct mixed |17964 /0|17194 /0|
| 0 |17178 /3|16932 /1|
| 2 |18738 /5|17194 /8|
| 4 |20822 /5|19036 /9|
| 8 |24744 /6|23236 /9|
| 16 |31660 /10|26784 /20|
| 36 |40032 /36|40032 /36|

Both select rank0, solely because three and one EXACT ZERO
corrections can store no vector (error nextafter zero). Further
4.38%/1.52% payload saving, no nonzero low-rank factor accepted
as globally cheaper in this 36-source cohort. Simple zero-row
elision preferable over adding shared basis complexity here.
A larger real inventory might amortize basis, but not demonstrated;
avoid speculative activation. All72 represented winners still
certified, not correctness or live behavior proof. No default/main/shared.
