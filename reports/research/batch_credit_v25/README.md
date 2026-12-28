# V25 — real batched/gated factor witness and time-density falsification

Started ~01:11 UTC. V24 showed near-exact singleton reconstruction at
bounded cost, but batch alignment, gated transport and distribution
shift were excluded. Here validate the actual FP32 externally-clocked
native owner with B=1/2/4, no gate, broadcast, per-sample, and completely
closed presynaptic gate; varying ACh and sleep phase. For each sample:
`L_b = error_b · post_gate_b · BCM(post_b)`;
`R_b = (.6 pre_b + .4 z_pre) · pre_gate_b`.
Native hom = `LᵀR/B * M` using aligned samples; correct FP32 aged-add
vs real native writer. Detached rank-r SVD of unmasked normalized
product, then mask reconstructed contact increment. No modification
of actual learning, mask or native time. Dense transient SVD is a
costly comparator; no speed claim.

5 seeds, 360 actual native events, 840 neuron sample-steps, 360
local synapse ticks, **360/360 exact aged-add**; 90/90 closed gates
zero, zero masked motion in reconstructed proposal. Among 90 nonzero
events per batch:

| B | full factors payload | rank1 relative error | rank2 relative error | rank-B relative error |
|---:|---:|---:|---:|---:|
|1|72 bytes|8.88e-8|8.88e-8|8.88e-8|
|2|136 bytes|.06775|1.184e-7|1.184e-7|
|4|264 bytes|.08983|.03712|1.226e-7|

Payload includes two vectors per sample/factor, alpha and tick;
not per-log mask digest, headers, clock, transient matrices, or
native preexisting state. Dense FP32 credit matrix alone 256 bytes.
Wrong outer-of-means relative error .11994 (B2), .14628 (B4).
SVD low-rank max errors .24651 (B2 rank1), .30053 (B4 rank1),
.16944 (B4 rank2). Full rank native aged-add bit exact only when
using actual factor evaluation; truncated/SVD isolated increment
is approximate. B4 full factors already exceed dense payload.
Not a universally efficient codec. No rank-adaptive approval; next
could evaluate explicit per-receipt error protection.

## Fresh time-density stress

Independent 3 seeds, 90 actual trajectories, 585 real singleton
events, 11,520 local synaptic ticks. Five target ages 2,16,40,80,112
across a 128-tick clock, target never disclosed to policy. All
missing-time queries abstain. 252-byte fixed three-slot log coverage:

| policy | 5 events | 8 events |
|---|---:|---:|
| first |22/45|14/45|
| recent |33/45|25/45|
| spread |20/45|14/45|
| hash |23/45|11/45|
| full |45/45|45/45|

Recent-3 retains 9/9 age2 and 9/9 age16 at both densities, but
age80/112 both **0/9** at eight events (at five events 3/9 each).
This confirms recency bias. Full 8-slot 612 bytes, no inference of
unobserved reward time, not production replay. First+recent
hybrid could give long-age coverage at cost of younger events.
A bounded log can abstain safely, not solve universal credit.

Total this phase: 945 measured native increments, 11,880 local
synaptic ticks. 26 focused CPU tests (V18,V22–25), user research
branch only, no G3/language release.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_batch_credit.py tests/test_research_factor_credit.py tests/test_research_projected_credit.py tests/test_research_cascading_credit.py tests/test_research_delayed_credit.py
python tools/probes/deep_research_v_batch_credit.py --output-dir /tmp/v25
```

Source directions: [TESS](https://arxiv.org/abs/2502.01837) and
[Traces Propagation](https://arxiv.org/abs/2509.13053) motivate
online local learning but differ from the actual source formula.
[OK-RTRL](https://proceedings.mlr.press/v97/benzing19a.html) is
an approximation of a different (full recurrent derivative) object.
Preserve existing native source contract.

Next: broaden beyond credit. V26 consider confidence-calibrated
episodic successor generalization beyond signed coordinate maps
(V20/V21 XOR negative), with a low-degree algebraic comparator,
actual native observed source and target plus no leakage. Read new
literature on hyperdimensional binding and algebraic memory before
designing the test; no content inference from labels.
