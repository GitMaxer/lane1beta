# V58 — key covariance uncertainty for native CA3 association

02:29–02:30 UTC. [Kalman Delta Networks v3](https://arxiv.org/abs/2609.07816v3)
explicitly tracks memory uncertainty; this is a new bounded
research comparator, not paper reproduction. Native bipolar
keys masked per row to exclude forbidden diagonal. Shared
prior P, normalized k/√N for covariance update, R=.1,
process q=.01. Row gain P x_mask/(RN+x_maskᵀP x_mask),
residual native target minus current drive, box clamp. Diag
approximation stores N FP64 scalars (512B); full shared P
N² FP64 (32768B) plus native 16384B association matrix;
surprise variant adds bounded residual-scaled rank-one
directional process inflation. All posterior PSD verified.
Shared P not row-specific exact Bayesian filter; no trainable
network or hardware efficiency claim. Two focused tests.

Fresh 8 native streams as V57, independent/correlated,
1152 source local ticks,2560 actual native pair calls,
1000 actual native retrieval calls. 24 initial pairs twice,
8 explicitly conflicting observed targets twice. At24 clean,
native exact5/96 and9/96; delta30/96,32/96; full covariance
45/96,44/96. At64, 8 flipped bits:
|regime|native|delta|diag|full|surprise|
|---|---:|---:|---:|---:|---:|
|independent|1|25|24|24|23|
|correlated|0|29|29|28|28|

Full covariance reduces direct MSE .525→.402 and.498→.397,
native bit accuracy .799→.810 and.814→.835, but exact recall
does not improve over simpler delta on 8-bit queries.
Full exact clean39/96,41/96 vs delta36/96,37/96.
Protected retention weak (6/64 on both); false exact
recognition on distinct novel codes delta10/45,3/44;
full8/45,6/44; no reliable safety improvement. Surprise
inflation not superior, full covariance extra state expensive.
No default activation. Next V59 scalar Kronecker rule
explicitly separates recognition from target-vector retrieval;
verified old-pair erasure and catalogue ranking.
