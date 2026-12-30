# Y230 — stronger knowledge acquisition under clustered experience

**Detached candidate.** Actual Wave15A independently mutable learned residual M at unchanged Θ; six fresh seeds 10313/10321/10331/10333/10337/10343 × 256/512D × isotropic or 85%-clustered sensory candidate pools × budgets 16/24/40 × random/D-opt/A-opt. 216 matched model arms, 31,104 held 1/2/8-hop queries, independent source groups and held inputs, target noise .025. Selection only sees x and declared IDs, never y. Original Memory.acquire and certify, source-disjoint calibration/validation; 2/2 tests include shuffled-target invariance of selection and same-source revision/revalidation with protected B and Θ unchanged.

Each panel below aggregates 12 worlds × 48 queries × 3 lengths = 1,728 held paths. Strict independent relative squared error <1e-3; wrong means accepted but misses threshold, not necessarily incorrect fact (these are inferred vectors).

| Pool | Budget | Method | Mean condition of design | Correct / wrong / refused |
|---|---:|---|---:|---|
|Isotropic|16|random|13.74|1347/117/264|
|Isotropic|16|D|2.03|1370/43/315|
|Isotropic|16|A|2.00|1369/34/325|
|Isotropic|24|random|7.20|1439/19/270|
|Isotropic|24|D|1.57|1371/13/344|
|Isotropic|24|A|1.58|1374/10/344|
|Isotropic|40|random|4.16|1454/1/273|
|Isotropic|40|D|1.32|1367/3/358|
|Isotropic|40|A|1.31|1365/1/362|
|Clustered|16|random|1829.81|48/1048/632|
|Clustered|16|D|4.88|1357/95/276|
|Clustered|16|A|4.78|1371/81/276|
|Clustered|24|random|799.97|355/1105/268|
|Clustered|24|D|5.11|1423/27/278|
|Clustered|24|A|5.09|1417/34/277|
|Clustered|40|random|315.62|798/666/264|
|Clustered|40|D|7.77|1447/12/269|
|Clustered|40|A|7.98|1445/12/271|

**Key result:** under clustered evidence, D-opt at 16 observations/role significantly outperforms random at 40 (1,357 vs 798 correct; 95 vs 666 wrong, 60% fewer fit observations). At equal 24, 355→1,423 correct and 1,105→27 wrong. At isotropic 24/40, random admits more correctly completed cases and active selection is more conservative: no universal replacement. A vs D varies; no single winner across settings. Conditioning improvement is predicted by the information design; learned held result is a separate measurement. Current operator admission/scope gates remain unchanged, no source authentication assumption. Actual numeric memory bytes depend on fit budget; no whole-organism storage/speed claim. Candidate availability and true source independence are required. [Raw outcomes](results.json), [protocol](PLAN.md).
