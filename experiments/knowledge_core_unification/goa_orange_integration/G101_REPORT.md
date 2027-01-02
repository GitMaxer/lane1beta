# G101 — independent real observed-domain task contrastive replication
Official MHEALTH (DOI 10.24432/C5TW22, pinned archive 16ad0ce7…) and PAMAP2 (DOI 10.24432/C5NW2H, archive 6c2282b5…, exact descriptor digest in manifest), actual synchronized accelerometer windows averaged actor/activity as observed endpoints. Six fresh seeds each dataset, all six ordered pairs among three physical sensor views (72 panels); FIT/SEL/HELD actors disjoint: MHEALTH6/2/2, PAMAP2 4/2/2. Eight/six known activity types, rest entirely omitted from FIT/SEL. FIT-only normalization, independent selection of fixed regularizer grid, 256-step max, candidate scores before matching exact label. Compare raw direct, same-budget affine MSE, budget-matched regularized CCA (inspired by [Andrew et al. CCA](https://proceedings.mlr.press/v28/andrew13.html)), positive and directed diagonal, full directed same budget and same-dose within-actor shuffled paired source. No residual CAL adequate for independent actor coverage, so no conformal or native qualification.

| Known actual view retrieval | MHEALTH top1 /576 | actor mean MRR | PAMAP2 top1 /432 | actor mean MRR | model bytes |
|---|---:|---:|---:|---:|---:|
| raw identity |290|.6995|194|.6732|0|
| raw affine |411|.8429|216|.7136|576|
| CCA budget |412|.8463|218|.7064|≤576|
| raw diagonal |310|.7273|227|.7229|64|
| cross diagonal |325|.7474|227|.7303|128|
| full cross |460|.8934|226|.7358|576|
| shuffled full |72|.3342|45|.3374|576|

Full matched orientation MHEALTH improves same-parameter affine 49 top1 (+11.9%), best identity/affine/CCA strictly17/36 panels and ties11; actual pairing beats same-dose shuffle. PAMAP2 improves mean MRR modestly, top1 compact diagonal227 slightly exceeds full226; full strictly beats best baseline9/36, ties4, heterogeneous. All36 full FIT optimization flags per domain converge in 256 iterations. MHEALTH unseen-only full175/288 vs affine164, mixed453/864 vs446; PAMAP2 unseen-only131/144 vs direct127, mixed240/576 vs affine231/compact246. Entire unseen contexts are diagnostics, no factual or deployment authority. Cases reuse a fixed small population across seeds, not 72 independent source populations. 
Numerical role-specific learned orientation is promising where actual paired-view relation credit predicts task usefulness. It is not generic curved geometry superiority, not causal intervention or organism language proof. CCA/mean raw comparators remain strong and compact; select only from current independent validation. No HKB writes.
Reproduce `python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_contrastive_sensor_replication --mhealth /path/mhealth.zip --pamap /path/goa-sync-descriptors.json --shards /path/replication`.
