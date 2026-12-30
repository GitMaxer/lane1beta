# Y93: teacher-progress preservation sensitivity (no native retuning)
Re-evaluate already recorded feasible Y85 directions under tighter
teacher-dot floor. No new direction fit, no held labels, no native
run. Same actual phase3 current W/current source-only probes and
actual historical CE gain/error. All constraints and original norm
remain from Y85 feasible set; choose maximum actual read dot only
among candidates meeting teacher threshold. FP64 local score
forecast; .90 reproduces actual rounded Y85 gain within1e-6.

| Minimum teacher-dot fraction | Improved source read dot /18 | Sum predicted teacher margin gain | Sum predicted read margin gain |
|---|---:|---:|---:|
| .90 |18|11.1967|12.2310|
| .95 |18|11.7402|11.8014|
| .98 |17|12.0002|11.3269|
| 1.0 |0|12.1206|10.5502|

.95 retains +11.86% read margin gain vs teacher trust and
minimum actual teacher dot fraction .95056; .98 retains +7.36%
read gain. This is training-only mathematical sensitivity,
not a reason to alter already preregistered or running Y86 .90.
Potential prospective separate safety arm after actual outcome;
no post-hoc held selection and no native proof.
