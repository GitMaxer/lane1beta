# M321 — локальная адаптация α на фактической branch physiology

Три свежих Flat, независимые endpoint groups FIT4/CAL3/HELD3 на seed. 8256 physical ticks +192 warm,72/72 exact replay. Local per-neuron covariance of actual rich-minus-zero seven branch drives, principal axis projected orthogonal to baseline mean; nonnegative native alpha range .1–2.5. CAL chooses global strength under ≤1% source-transfer-signal baseline drift, no endpoint labels/token outputs. Principal/diverse/coordinate-permuted control with same observation budget, unchanged stock synaptic weights. Candidate α changed intentionally only before held read; no online output fitting.

| Arm | Correct branch /9 | Correct tree g /9 | Correct soma /9 | Correct spikes /9 | Wrong spikes /9 | Correct Mesh /9 |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged |9|5|3|2|2|2|
| Principal |9|6|3|2|2|2|
| Permuted |9|6|3|2|2|2|
| Diverse |9|6|2|2|2|3|

Each learned mode modified4480 local α elements; principal CAL steps [.125,0],[.0625,.25],[.25,.125]. The identical spike top1 across all modes, including sham, rejects a specific semantic advantage. Moreover principal held no-source soma drift MSE .7363 vs permuted .0695/diverse .0886, even with CAL drift constraint. Correct source response remains at branch, not spike; no default. Unit bounds, actual CAL constraint and no label input passed.
