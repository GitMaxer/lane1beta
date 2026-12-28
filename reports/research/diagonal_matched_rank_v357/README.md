# V357 actual native diagonal-restored covariance ridge

Matched original native sensory count/first-latency source recordings and spike hashes, explicit teacher class labels. Exact running coordinate variance and cross-statistics, bounded streaming Frequent Directions factor B, restored covariance BᵀB + diag(v − diag(BᵀB)). Woodbury solve vs dense exact, no claim of preserving weak directions or exact logits. Source training-only validation selects per-mode rank; frozen on reserve. Equal-rank order controls compare original old→new, new→old and independently shuffled observation order. Original rows needed for deletion/rebuild, not supported by approximate sketch. Tensor storage excludes original row archive and process overhead. 

|Owner|Mode|Rank|Stage/order|Held-out correct|Exact reference correct|Tensor bytes|Relative Gram error|
|---|---|---:|---|---:|---:|---:|---:|
|3697|restored|4|old_new|23/40|21/40|30840|0.13157|
|3697|truncated|4|old_new|21/40|21/40|30840|0.14735|
|3697|restored|4|new_old|22/40|21/40|30840|0.13113|
|3697|truncated|4|new_old|18/40|21/40|30840|0.14661|
|3697|restored|4|shuffled|25/40|21/40|30840|0.13217|
|3697|truncated|4|shuffled|21/40|21/40|30840|0.14793|
|3697|restored|16|old_new|22/40|21/40|55512|0.045003|
|3697|truncated|16|old_new|11/40|21/40|55512|0.058528|
|3697|restored|16|new_old|20/40|21/40|55512|0.043975|
|3697|truncated|16|new_old|11/40|21/40|55512|0.057135|
|3697|restored|16|shuffled|21/40|21/40|55512|0.046427|
|3697|truncated|16|shuffled|16/40|21/40|55512|0.060155|
|3701|restored|4|old_new|22/40|20/40|30840|0.1411|
|3701|truncated|4|old_new|15/40|20/40|30840|0.15883|
|3701|restored|4|new_old|20/40|20/40|30840|0.14048|
|3701|truncated|4|new_old|14/40|20/40|30840|0.15805|
|3701|restored|4|shuffled|20/40|20/40|30840|0.1376|
|3701|truncated|4|shuffled|18/40|20/40|30840|0.15507|
|3701|restored|16|old_new|20/40|20/40|55512|0.044145|
|3701|truncated|16|old_new|14/40|20/40|55512|0.058929|
|3701|restored|16|new_old|23/40|20/40|55512|0.043589|
|3701|truncated|16|new_old|9/40|20/40|55512|0.058635|
|3701|restored|16|shuffled|19/40|20/40|55512|0.0452|
|3701|truncated|16|shuffled|11/40|20/40|55512|0.060613|

Source: [CORAL variance restoration preprint](https://arxiv.org/abs/2611.23040). Positive classification on sampled visual owners does not establish exact preservation or general superiority; acoustic source selects larger rank.

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
