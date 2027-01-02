# G100 — predictive task-trained directed orientation
Motivation: metric learning from task-specific neighbor credit rather than representation reconstruction; [Weinberger & Saul, LMNN](https://www.jmlr.org/papers/v10/weinberger09a.html), [Goldberger et al., NCA](https://proceedings.neurips.cc/paper/2004/hash/42fe880812925e520249e808937738d2-Abstract.html). This experiment optimizes actor-balanced softmax over explicit same-actor paired view candidates, not a reproduction of those methods. Positive diagonal weights produce PSD Euclidean/phase metrics. Directed cross-score `d(x,y)=(-2 x^T A y + y^T diag(b) y)/D` with b≥0 is not a symmetric metric or necessarily nonnegative; its omitted source norm is query-constant. Full A+b contains 156 FP64 coefficients at12 input dims, equal 1248B raw affine. Compact diagonal A+b192B; positive diagonal96B. FPE weights over fixed harmonics optional; account basis, norm and all trained weights.

Six fresh WISDM actor splits ×2 view directions,24FIT/6 independent model-select/10 residual CAL/11 HELD, known12 vs entire omitted6. Actual coarse actor/activity paired views, not independent truth or causal interventions. Same explicit candidate observations, opaque candidate IDs ordered independently, score without labels, audit actual match after score. Raw affine hyperparameter chosen independent selection actors, same for task optimization. All arms 1,546 known held queries/132 actors; raw results shared across 32/128 phase width, do not double count.
| Arm | model bytes | top1 | MRR | actor-joint coverage rank set | selected candidate volume |
|---|---:|---:|---:|---:|---:|
| raw direct |0|308|.4154|126/132|97.1%|
| raw affine MSE |1248|342|.4344|127/132|95.0%|
| raw positive diagonal |96|349|.4443|125/132|97.3%|
| compact directed cross |192|418|.4821|123/132|94.1%|
| full directed cross |1248|476|.5182|128/132|90.6%|
| shuffled matched-dose full |1248|87|.2225|132/132|100%|
| phase 32 rotor + learned weights |768|273|.3644|132/132|100%|
| phase 128 weights |1024|287|.3878|132/132|100%|

Full cross same model bytes improves top1 over affine in12/12 panels (342→476, +39.2%); direct11/12; diagonal compact exceeds full on some individual panels. Full matched within-actor shuffle strongly worse; actual positive diagonal349 vs shuffled330. Rank sets still large; no semantic qualification or general phase advantage. On shifted unseen-only candidate scopes full top1 284/774 vs direct281 and raw affine213, mixed495/2320 vs356/323; diagnostic, not allowed operation. No model-specific causal claim.
 
Optimizer sensitivity (same held, not new independent replication): only2/12 full fits reached original96-step convergence flag; predeclared frozen selected-reg additional 256 steps without changing model selection, all12 losses decreased, mean projected KKT residual .000325→.00000408;7/12 flag success, top1 476→477, MRR .51815→.51754, rank set volume91.3% and127/132 actors; shuffled87→88. This removes material iteration-budget concern but does not assert universal convergence. Independent-domain replication in G101. Exact analytic gradient, positive metric and typed direction guards tested. 
Reproduce `benchmark_contrastive_wisdm` on pinned WISDM descriptor cache and `benchmark_contrastive_wisdm_refine` on original JSON plus same shards. Actual source/target descriptor identities and scores hash-pinned; no raw records copied; timings local numerical work only.
