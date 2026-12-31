# P154 — Local causal phase-subspace eligibility: NO-GO

Native Flat and actual training, eight arms, 2619 physical ticks; unit tests 2/2. Strictly causal prior feature history, rank≤3 SVD, same per-event readout update norm, no forward decoder changes.

| Seed | Arm | Residual applied/events | Old train after | New train | New held |
|---|---|---:|---:|---:|---:|
|10639|mean|25/28|1/4|0/8|0/8|
|10639|opposite|25/28|1/4|1/8|0/8|
|10639|pooled|29/31|0/4|0/8|0/8|
|10639|stock|0/29|0/4|0/8|0/8|
|10643|mean|20/23|2/4|1/8|0/8|
|10643|opposite|20/23|1/4|1/8|0/8|
|10643|pooled|23/25|2/4|1/8|0/8|
|10643|stock|0/25|0/4|0/8|0/8|

All eight old/new gates fail; every held new answer 0/8. Opposite rank-3 two new train answers across 16, pooled one, opposite mean one, stock zero. P149 held gains do not replicate. No promotion; prolonged curriculum P155 separately tests whether acquisition itself is undertrained.

## Research linkage
- [Farajtabar et al., Orthogonal Gradient Descent (AISTATS 2020)](https://proceedings.mlr.press/v108/farajtabar20a.html): project parameter gradients away from old task output-gradient subspaces. Our local rank-one input eligibility projection is not OGD and does not guarantee old outputs when physical features drift.
- [Saha et al., Gradient Projection Memory (ICLR 2021)](https://openreview.net/pdf?id=3AOj0RCNC2): retain activation SVD subspaces per task to guide orthogonal gradients. P154 uses eight recent causal features and teacher phase only, not task-level old-state memory.
- [Scaled Gradient Projection (AAAI)](https://ojs.aaai.org/index.php/AAAI/article/download/26157/25929): soft rather than absolute suppression can preserve transfer. Candidate next experiment only after obtaining acquired old states; no biological validation from algorithmic similarity.
