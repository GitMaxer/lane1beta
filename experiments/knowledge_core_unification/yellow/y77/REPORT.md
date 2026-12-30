# Y77: acquisition-maximizing old-margin constrained rank-one direction
Y76 suggests acquisition and interference both matter. CAGrad
(NeurIPS 2021 https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html)
balances conflicting local objectives; TRGP
(https://arxiv.org/abs/2202.02931) selects related gradient subspaces.
Here use the native local SGD rank-one geometry, not an external
optimizer or many task gradients. Maximize current source progress
x·z subject to old all-rival slabs l<=Qz<=h and ||z||<=||x||.
Ordinary feasible projection z=Proj_C(x) may leave norm budget
unused. For exact projections along s*x, norm is nondecreasing
with s; search s in [1,64] using bounded doubling/bisection,
project each candidate, then if necessary shrink toward feasible
origin to original norm. Retain best verified feasible dot, never
less than ordinary projection. Approximate bounded Dykstra means
no global optimality claim. This respects actual gain/error;
fixed current teacher target-versus-rival improvement monotone
in x·z (positive CE target vs negative rivals).

Same actual Y54 full native W capture, 18 actual historical
ONSET error/gain candidates, 18 older source features (12 positive),
216 protected trial rows. Each alternative independently applies
actual native local SGD FP32 on a clone and independently scans
all50,257 rival scores. No new native training or semantic proof.

| Direction | Actual FP32 old floor losses | Crossings | Sum own margin gain |
|---|---:|---:|---:|
| Stock |47|38|13.2726|
| Ordinary slab |0|0|8.6525|
| Safe ray |0|0|5.7760|
| Acquisition trust |0|0|10.9729|
| Same trust-norm dose |47|38|13.2726|

Trust +26.8% own gain over slab, 82.7% of original stock gain;
16/18 improved, 360 bounded candidate tests, 0 solver fallbacks,
norm ratios .99999974–1.00000000. Same-norm scalar does not protect.
Four unit tests incl exact two-dimensional boundary, no feasible
motion, unchanged and random feasibility. Needs actual native
sequential speech/event/retention evidence; Y23 known physiological
regression and Y72 current native tests remain relevant.
