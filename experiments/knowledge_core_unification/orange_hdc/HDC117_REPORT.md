# HDC117 — pair-balanced scalar code exact slope / capacity

Motivated by recent [Rachkovskij et al., Neural Computation Dec2026](https://arxiv.org/abs/2609.38471), our orthogonal endpoint uses half total bits flipped rather than paper's all-bits linear endpoint. Mathematical exact 1−4|floor(na/Q)−floor(nb/Q)|/D, n=D/4, max discrepancy <4/D. 48 fixed panels; Hamming weight exactly D/2 at every level, exact packed multi-step transition and stale word rejection. RMSE vs ideal bipolar cosine:

| D | Q | Paired RMSE | Random endpoint RMSE | Duplicate all-pair codes |
|---:|---:|---:|---:|---:|
|64|16|0|.08393|0|
|64|64|.02505|.08090|96|
|256|64|0|.04445|0|
|516|64|.00323|.04319|0|
|516|256|.00318|.04290|127|
|4096|256|0|.00934|0|

Above capacity Q>D/4 exact ordinal levels collide; choose resolution bounded by physical feature/field capacity. Current stored permutation plus initial bytes5D, no guaranteed memory win vs small packed full levelbook; seed reproduction may avoid persistent full table but generation time remains. HDC119 stateless bijective reconstruction and versioned scalar state. Direct actual scalar remains more compact. No factual or native physiological replacement.
