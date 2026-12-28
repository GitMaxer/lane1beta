# V352 actual native diagonal-restored covariance ridge

Matched original native sensory count/first-latency source recordings and spike hashes, explicit teacher class labels. Exact running coordinate variance and cross-statistics, bounded streaming Frequent Directions factor B, restored covariance BᵀB + diag(v − diag(BᵀB)). Woodbury solve vs dense exact, no claim of preserving weak directions or exact logits. Source training-only validation selects per-mode rank; frozen on reserve. Equal-rank order controls compare original old→new, new→old and independently shuffled observation order. Original rows needed for deletion/rebuild, not supported by approximate sketch. Tensor storage excludes original row archive and process overhead. 

|Owner|Mode|Rank|Stage/order|Held-out correct|Exact reference correct|Tensor bytes|Relative Gram error|
|---|---|---:|---|---:|---:|---:|---:|
|3709|restored|64|joint|14/40|14/40|174760|5.1248e-06|
|3709|truncated|64|joint|14/40|14/40|174760|1.2998e-05|
|3709|diagonal|4|joint|2/40|14/40|51400|0.98163|
|3719|restored|64|joint|14/40|14/40|174760|4.93e-06|
|3719|truncated|64|joint|14/40|14/40|174760|1.3367e-05|
|3719|diagonal|4|joint|5/40|14/40|51400|0.98208|

Source: [CORAL variance restoration preprint](https://arxiv.org/abs/2611.23040). Positive classification on sampled visual owners does not establish exact preservation or general superiority; acoustic source selects larger rank.

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
