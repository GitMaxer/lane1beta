# V351 actual native diagonal-restored covariance ridge

Matched original native sensory count/first-latency source recordings and spike hashes, explicit teacher class labels. Exact running coordinate variance and cross-statistics, bounded streaming Frequent Directions factor B, restored covariance BᵀB + diag(v − diag(BᵀB)). Woodbury solve vs dense exact, no claim of preserving weak directions or exact logits. Source training-only validation selects per-mode rank; frozen on reserve. Equal-rank order controls compare original old→new, new→old and independently shuffled observation order. Original rows needed for deletion/rebuild, not supported by approximate sketch. Tensor storage excludes original row archive and process overhead. 

|Owner|Mode|Rank|Stage/order|Held-out correct|Exact reference correct|Tensor bytes|Relative Gram error|
|---|---|---:|---|---:|---:|---:|---:|
|3697|restored|4|joint|23/40|21/40|30840|0.13157|
|3697|truncated|64|joint|21/40|21/40|145976|0|
|3697|diagonal|4|joint|14/40|21/40|30840|0.97066|
|3701|restored|4|joint|22/40|20/40|30840|0.1411|
|3701|truncated|64|joint|20/40|20/40|145976|0|
|3701|diagonal|4|joint|17/40|20/40|30840|0.97073|

Source: [CORAL variance restoration preprint](https://arxiv.org/abs/2611.23040). Positive classification on sampled visual owners does not establish exact preservation or general superiority; acoustic source selects larger rank.

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
