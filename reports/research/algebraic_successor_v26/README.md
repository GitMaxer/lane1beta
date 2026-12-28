# V26 — algebraic successors beyond V20 coordinate map

Start ~01:14 UTC, fresh actual native DHT owners on the research
branch. V20/V21 signed coordinate map succeeded on permutations
but refused XOR. VSA's bipolar multiplication is XOR modulo a
sign convention, motivating sparse unary/pair monomials and an
exact affine GF(2) comparator. Sources: [IBM Research VSA framework](https://research.ibm.com/publications/vector-symbolic-architectures-as-a-computing-framework-for-emerging-hardware),
[Kleyko et al., survey](https://arxiv.org/abs/2111.06077) and
[compositional decoding study](https://pubmed.ncbi.nlm.nih.gov/37187162/).
Not a novel native learned physiology claim.

Train only on actual witnessed current native CA3 population pairs
with exact adjacent chronology from V20. Sparse model evaluates 64
unary and 2016 pair bipolar monomials per output; require unique
exact correlation magnitude1 and runner-up gap≥.15 for all
64 coordinates. Affine GF(2) row reduction learns arbitrary parity
within fixed input dimension, intercept included; requires rank65
and consistent observations, otherwise abstains. No target data in
pre-observation proposal; separately observe actual target native
recall, exact proposal digest, cosine≥.9 margin≥.1 and actual
chronology. This verifies candidate only after target observation,
not new recall, autonomous generation or truth. Guarded journal
digest and source lineage prevent stale/fit-family reuse, no
native weight or feature-state mutation.

## New actual panel

20 independent owners (2 seeds × train40/75 × five regimes), 2540
native resident episodes, 1150 actual calibration edges, 120 heldout
trajectories, 480 detached proposals/abstentions, all 120 source/target
already natively recalled. Each table cell 12 heldout. Exact+verified
count below (zero erroneous confirmed native ID).

| Train | Regime | ridge | coordinate | sparse | GF2 |
|---:|---|---:|---:|---:|---:|
|40|permutation|0|12|12|abstain|
|40|XOR pair|0|abstain|12|abstain|
|40|mixed unary/pair|0|abstain|12|abstain|
|40|degree3|0|abstain|abstain|abstain|
|40|regime switch|0|abstain|0|abstain|
|75|permutation|12|12|12|12|
|75|XOR pair|0|abstain|12|12|
|75|mixed unary/pair|0|abstain|12|12|
|75|degree3|0|abstain|abstain|12|
|75|regime switch|0|abstain|0|0|

40 train: GF2 rank40, no false certainty; sparse exact XOR/mixed
where V20 ridge failed (~.497/.677 bit accuracy). 75 train: GF2
rank65, solves previously unmodeled degree3 parity exactly. **Switch
from pair to triple** after train produces confident but wrong
proposals (bit accuracy ~.495 at40, .534 at75), no native
verification. Exact training fit is not a drift detector. No
promotion into default generation. GF2 is valid only for affine
parity rules, not arbitrary nonlinear functions, structured language,
or a discovered semantic law. Model stores calibration reference
inventory (source/target features) through base receipt; no compact
total-memory reduction claimed. Heldout actual next observations are
already present in native DHT; proposal never looks up future target
until the explicitly separate verification receipt.

5 focused tests including underdetermined/inconsistent GF2, sparse
out-of-class refusal, native target absence, altered proposal, stale
model and actual native observed verification. Combined research
suite later verified independently.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_algebraic_successor.py tests/test_research_successor_map.py
python tools/probes/deep_research_v_algebraic_successor.py --seeds 683 691 --train 40 75 --test 6 --output-dir /tmp/v26
```
Next: add train-time calibration reserve/noise and non-affine
negative control; use observed prediction errors to request a
separate verified revision, not overwrite a learned map automatically.
