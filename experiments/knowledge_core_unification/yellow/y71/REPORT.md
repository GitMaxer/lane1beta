# Y71: exact all-rival slab for native rank-one learning
Y70 identified wrong-content ONSET loss despite intact source rows.
GEM constrains new gradients against past loss (Lopez-Paz/Ranzato,
NeurIPS2017 https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html);
OGD preserves prior outputs through gradient subspace
(Farajtabar et al., AISTATS2020 https://proceedings.mlr.press/v108/farajtabar20a.html);
GPM uses representation subspaces (Saha et al., ICLR2021
https://arxiv.org/abs/2103.09762). Do not import generic model
training. Native local SGD already has exact rank-one form:
W' = W + eta z e^T. For each actual historical correct source
feature q and target t, require every rival j:
  eta(e_t-e_j)(q·z) >= floor - (s_t-s_j),
  floor=min(s_t-max_{j!=t}s_j,.05) when current margin >0.
The constraint over the entire vocabulary is just one scalar slab
per source, lower=max(rhs/c) over c>0, upper=min(rhs/c) over c<0.
The origin is feasible. Dykstra projection minimizes distortion of
the original x, bounded norm; if convergence/feasibility fails,
ray attenuation is feasible. No external W fit, label at inference,
or claimed proof against representation drift/FP32 rounding.

Actual Y54 seed3803 complete common-time native full W, 18 original
historical source ONSET current probe features from prior contexts
0/1, of which12 currently positive, 18 actual historical ONSET
error/gain candidates from contexts2/3. Each independent hypothetical
update on a clone of actual W, same original native SGD and FP32
rounding, independent entire50,257-column FP64 before/after score.
Not actual new training or semantic acquisition, historical e.
| Mechanism | floor losses /216 protected trial rows | positive margin crossings | summed own margin gain |
|---|---:|---:|---:|
| Native stock |47|38|13.2726|
| All-rival slab |0|0|8.6525|
| Safe ray |0|0|5.7760|
| Same norm scalar dose |26|23|9.6580|

16/18 proposals active, no solver fallback; no speed claim.
Slab preserves more own margin gain than safe ray (+49.8%) while
both protect all216 trial rows. Scalar matched norm insufficient.
5 focused tests including omitted strong rival, exact reconstructed
margin, infeasible input refusal, inactive negative margin.
Next actual matched native known-seed localization with previous
qualified training-only probes and unchanged STOP/forward, no held
labels; local effects not guaranteed to preserve free speech.

## Relationship to prior Yellow Y23
Y23 already compressed selected pairwise rival constraints to scalar
bounds, with five content columns, Q4, fixed earlier training ONSET
features and joint ONSET/STOP protection. Its fresh-seed result was
positive (38/40 vs34/40 base) but known seed3233 regressed17→11/20
with six actual ONSET-silent outputs. This is not a new general
projection principle. New Y71 scope is strongest true rival across
the entire 50,257-column vocabulary, a single floor per source, and
Y72 prospectively tests actual read-refreshed original training
source probes, 8-context Q8, ONSET-only to avoid altering the prior
STOP guard. Physiological event support and complete speech are
mandatory outcomes, independently of local margin feasibility.
