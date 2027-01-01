# Y75: actual source-anchor geometry diagnostic
Y64 seed3847 stock vs zero, no new fitting, no W edit, no
inference policy. For each of 360 real held ONSET probes, compare
actual decoder feature to last actually scored training ONSET
features from all then-acquired sources. Exact actual source row
and target from original acquisition; no held labels enter the
coordinates. Ties counted pessimistically (unique source only).
Final72 queries per arm, stock44/72 native exact, zero42/72.

| Actual final panel | Stock | Zero |
|---|---:|---:|
| Full cosine nearest actual same source row |70/72|72/72|
| Read384 only nearest actual same row |71/72|72/72|
| Full restricted to known query context |72/72|72/72|
| Full nearest actual same row among native wrong |26/28|30/30|
| Read384 only among native wrong |27/28|30/30|
| Context restricted full among native wrong |28/28|30/30|

Population128 alone (stock) only1/72 uniquely correct source,
zero population all ties (expected). Global/context mean removal
and block balancing do not improve on original full/read.
Y70's cross-context wrong-content nearest pair diagnostic compared
same target across distinct source contexts; this test asks whether
a held wrapper is nearest its own original *source anchor* (different
question). Identity geometry is highly recoverable while native
free speech remains imperfect. This is diagnostic evidence, not a
proposal to answer by nearest row, target lookup or temporary
external classifier. Next diagnose fixed-feature W acquisition/
forgetting and representation transfer, not more geometric scaling.
