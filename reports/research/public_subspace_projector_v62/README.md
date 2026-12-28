# V62 — streaming observed-feature subspace with exact native ridge weights

02:35–02:42 UTC (implementation/test then actual native run).
New mathematical sufficient-statistic representation; previous
[existing compact support module](../../../ziwago/research/compact_projector.py) is not
this method. Native LocalProjector dense Gram G and cross
columns, centered onehot over all registered tokens. Maintain
orthonormal Q of actually observed feature span by two-pass
modified Gram-Schmidt. Coordinates p=Qᵀx, accumulate
G_r+=ppᵀ and sparse observed-token cross C_r, no raw row/target
archive. Solve W=Q(G_r+λI)⁻¹(C_r−mean_C) with exact shared
unsupported-column solution. Residual rank threshold 1e-10
relative, explicitly reports discarded residual; not universal
bit-exactness guarantee or peak memory/throughput claim.
At rank saturation benefit disappears. FP64 state, FP32
native projector output, receipt provenance metadata excluded
from payload bytes. No change native runtime.

Two fresh full native Flat 2×128 owners, SHA-pinned public
GPT2 tokenizer/VSA, oracle50/50. New original materials
ordered two-token tasks, same BPE bag swapped target, native
EOS, fixed287 competitors, no pretrained weights. 72 observed
teacher positions,0 eventless,336 actual acquisition ticks.
Actual common teacher observations, independent native free
for each weight candidate, full owner restored. Two fits per
seed (old then cumulative): rank18 and36, all four
FP32 candidate matrices bit-exact native ridge, teacher
logits and argmax exact; discarded residual0, QᵀQ
error ≤1.23e-15. Actual raw rollout rows **24/24 pairwise
identical**, 48 free runs,642 physical free ticks.

|stage|native dense stats bytes|V24-style compact support bytes|subspace bytes|ratio vs dense|
|---|---:|---:|---:|---:|
|old|3317080|2142480|77352|42.9×|
|cumulative|3317080|2150768|160456|20.7×|

Output projector separately592368B unchanged; compare
persistent learning statistics only. Native exact completions
old1/8, cumulative old0/8,new0/8, paired both-exact0.
Thus exact compact math does not solve language.
Two focused tests; next authenticate retractions and compress
inactive basis directions, compare clean rebuild.
