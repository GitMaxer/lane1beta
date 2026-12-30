# HDC78 — mean projection saves support but is not full prior-source protection

30 panels across 10 actual archived arms, 120 current eventful B TRAIN onset directions, actual A TRAIN/held source vectors from same snapshot. No response labels, no W, no score or behavior prediction. B3 median geometry:

| direction | new support | old train max abs | old held max abs | held/new ratio |
|---|---:|---:|---:|---:|
|raw|1.0000|.68254|.68495|.68495|
|mean rank1|.84233|.004492|.005330|.007005|
|mean + 2 tangent PCs|.71844|.000061|.000267|.000345|
|full old source span|.71834|~0|.000151|.000222|
|ridge .05|.73401|.013542|.014502|.020121|
|ridge .25|.76932|.059453|.061036|.081388|

A6 and B1 similar tradeoff. Mean-only reduces old held activation ~128× vs raw, retains ~84% source support vs ~72% full. Mean-only not exact training/held zero, and actual weight coefficients and margin may magnify residual interference. Full source row protection remains required; no rank-only safety. HDC79 reduced-span max-new-support subject to exact full-vocab signed margin intervals and norm cap (peer H6 geometry), with synthetic scores and actual source vectors only, before any native proposal.
