# V358 actual native diagonal-restored covariance ridge

Matched original native sensory count/first-latency source recordings and spike hashes, explicit teacher class labels. Exact running coordinate variance and cross-statistics, bounded streaming Frequent Directions factor B, restored covariance BᵀB + diag(v − diag(BᵀB)). Woodbury solve vs dense exact, no claim of preserving weak directions or exact logits. Source training-only validation selects per-mode rank; frozen on reserve. Equal-rank order controls compare original old→new, new→old and independently shuffled observation order. Original rows needed for deletion/rebuild, not supported by approximate sketch. Tensor storage excludes original row archive and process overhead. 

|Owner|Mode|Rank|Stage/order|Held-out correct|Exact reference correct|Tensor bytes|Relative Gram error|
|---|---|---:|---|---:|---:|---:|---:|
|3709|restored|4|old_new|10/40|14/40|51400|0.027924|
|3709|truncated|4|old_new|9/40|14/40|51400|0.032039|
|3709|restored|4|new_old|9/40|14/40|51400|0.030074|
|3709|truncated|4|new_old|9/40|14/40|51400|0.034088|
|3709|restored|4|shuffled|8/40|14/40|51400|0.029641|
|3709|truncated|4|shuffled|7/40|14/40|51400|0.033686|
|3709|restored|16|old_new|7/40|14/40|76072|0.0031226|
|3709|truncated|16|old_new|9/40|14/40|76072|0.0047338|
|3709|restored|16|new_old|11/40|14/40|76072|0.0027956|
|3709|truncated|16|new_old|6/40|14/40|76072|0.0043963|
|3709|restored|16|shuffled|10/40|14/40|76072|0.0029798|
|3709|truncated|16|shuffled|7/40|14/40|76072|0.0045436|
|3719|restored|4|old_new|14/40|14/40|51400|0.02968|
|3719|truncated|4|old_new|11/40|14/40|51400|0.033822|
|3719|restored|4|new_old|13/40|14/40|51400|0.031931|
|3719|truncated|4|new_old|8/40|14/40|51400|0.036044|
|3719|restored|4|shuffled|15/40|14/40|51400|0.03116|
|3719|truncated|4|shuffled|9/40|14/40|51400|0.035214|
|3719|restored|16|old_new|17/40|14/40|76072|0.0036234|
|3719|truncated|16|old_new|14/40|14/40|76072|0.0053772|
|3719|restored|16|new_old|17/40|14/40|76072|0.0036035|
|3719|truncated|16|new_old|8/40|14/40|76072|0.0054567|
|3719|restored|16|shuffled|14/40|14/40|76072|0.0037766|
|3719|truncated|16|shuffled|11/40|14/40|76072|0.0056636|

Source: [CORAL variance restoration preprint](https://arxiv.org/abs/2611.23040). Positive classification on sampled visual owners does not establish exact preservation or general superiority; acoustic source selects larger rank.

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
