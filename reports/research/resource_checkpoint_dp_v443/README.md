# V443 actual native bounded checkpoint trajectory compression

Actual native compact-only resource and dense comparator across genuine source events, native aging/pruning/rebirth, exact drives/resource clocks/tensors, mask-bound individual checkpoint restore. 352 actual checkpoint archives encoded into bounded independent keyframe or exact XOR series, trusted archive SHA and per-frame digest, random reverse retrieval exact original archive bytes and original mask-based restoration. Actual raw archive total484824B; independent zlib payload240069B; bounded series payload184257B and total including metadata233983B; delta frames197. Numeric source identities pinned from prior actual native experiments. No hardware throughput or whole runtime reduction claim.

Same authenticated metadata format depth0 baseline vs bounded delta and, where tested, optional exact byte shuffle/modular uint32 residual (whole-byte transform, not ULP approximation). Each frame exact original bit pattern, choose shortest payload based only on observed bytes. 

|Depth[:advanced][:variable]|Greedy total bytes|Payload bytes|Delta frames|Encode ms|Random decode ms|Offline DP bytes (0 absent)|DP encode ms|
|---|---:|---:|---:|---:|---:|---:|---:|
|3:False:False|233983|184257|197|28.44|6.36|233983|28.18|
|7:False:False|233983|184257|197|25.26|5.73|233983|26.21|
|3:False:True|233981|184248|198|32.72|5.84|233981|39.37|
|7:False:True|233976|184145|212|38.01|5.78|233944|46.15|
|3:True:True|232900|183014|199|88.02|6.10|232855|114.96|
|7:True:True|232891|182893|215|94.65|7.01|232810|131.46|
Optional variable-length reference is exact truncate/zero-pad to current frame size; frame digest and predecessor depth verified. Greedy choice can consume depth and make later keyframe worse. Offline DP over already acquired source frames minimizes full encoded record metadata and payload under bounded depth; not used in live native computation.

Sources: [LMC lossless incremental checkpoint analysis](https://arxiv.org/abs/2505.09810), [ULPack reference-conditioned preprint](https://arxiv.org/abs/2610.14184). Our bytewise/word modular transforms are independent, not exponent-conditioned paper codec.

Machine-readable [summary](summary.json), [per-record rows](rows.jsonl). Research-only; no main/default change or execution permission.
