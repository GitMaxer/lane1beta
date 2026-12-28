# Passive stage: source stability, physical read drift
Read-only analysis of [published native-read-span receipts e212e48c](../../native-read-span), not a new physical run. Same actual seed1883 with two paired policies (teacher-only statically protected vs +native train-read). For all **48 old A cases at B120/240/360 across both arms** the actual raw query, chosen query, first distribution query SHA, selected pole IDs and pole-vector SHA remain identical to their corresponding A360 case. This includes the one unavailable old A. Thus observable source-transport change cannot explain old read drift in this particular pair.

For 47 eventful old A cross pairs, compare the actual same-prefix first read features in 516D: [0:64] afferent, [64:128] onset history, [128:384] binding, [384:512] projected population, [512:516] rates. Fractions below are squared L2 read change, not attribution of logits or independence among blocks (history/binding constructed from the same afferent u at onset). All eventless are explicitly omitted from geometry.
| B ticks | teacher-only A wrong /8 | wrong A squared change: afferent/history/binding | expanded A eventful wrong / available | wrong A squared change: same blocks |
|---|---:|---:|---:|---:|
|120|2|94.0%|2/8|94.1%|
|240|3|96.1%|4/7|93.4%|
|360|4|95.0%|4/8|96.0%|

For example, old heldout red in teacher-only final has exact same cue but final zonal winner counts [0,0,242]→[0,0,0,33], and ~97.3% of squared read difference in the first three dependent blocks. E/T/Mesh/router stored weights were exactly unchanged in the prior experiment. This points to physical final winner/afferent grounding downstream of stable cue as the next lever, not an isolated causal proof. Native local cortical and apical write inhibition and actual per-zone mass/afferent receipts are future stages of this fixed hour cycle. No use of heldouts for a candidate basis, no production changes.
