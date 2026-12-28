# V24 — bounded time-addressed native singleton factor receipts

Started ~01:09 UTC. V23's equal-byte low-rank learned projection lost
contact identity. Instead exploit the **existing** native singleton
outer-product structure (not a new learning law). At the actual
externally-clocked FP32 Genesis `learn` boundary after the native
`advance_time`, compute:
```
left  = error * (1 if post > theta_m else .5)
right = .6 * current_pre + .4 * native_z_pre
alpha = (.5 + .5*ACh) * (.15 if sleep_phase else 1)
hom   = (left @ right^T) * native_mask
eligibility_after = eligibility_aged.add_(hom, alpha=alpha)
```
The last expression is tested **bit exact** against the real native
writer; an isolated increment reconstructed from two stored factors
may differ from actual after-before because FP32 addition rounds with
the old reservoir. Keep these distinctions. Batch>1, pre/post
transmission-gating and other source contracts were not admitted here.

The bounded log stores FP32 left/right/alpha, int32 ticks and one
int32 last-tick cursor, 32-byte validated mask digest. Native mask is
already owned, no duplicate matrix, Python policy/config header not
counted. Three records at 8×8 = 3×(8+8+1+1)×4 + 4 +32 = **252
bytes** vs native 256-byte dense FP32 trace; all five records 396
bytes. Actual pre-existing native eligibility remains in every arm.
No claims about whole-owner memory savings. Time address explicitly
provided by controlled experiment, not guessed from reward or token.
No use of future target time when recording. Exact absent/evicted
timestamp abstains; no nearest-time fallback, no write or replay.

## New actual panel

5 fresh seeds, 150 disposable trajectories, 750 actual native
singleton eligibility updates with varying ACh .2/.5/.8 and actual
sleep-phase rules, 19,200 local synaptic ticks (neuron only at event
seam). **750/750 exact aged-add state**; max absolute stored factor
increment error 8.941e-8, max retained relative error 4.158e-7.
No native reward was applied in this panel; this is the measured
credit increment, not a causal delayed learning success.

| Policy | bytes | separated covered | adjacent covered | total |
|---|---:|---:|---:|---:|
| first 3 |252|33/75|34/75|67/150|
| recent 3 |252|58/75|61/75|119/150|
| temporal spread 3 |252|48/75|26/75|74/150|
| deterministic time-hash 3 |252|22/75|37/75|59/150|
| all 5 |396|75/75|75/75|150/150|

All 750 closed-memory absent-time queries abstained, no false time
address. Recent-3 gives 119/150 near-exact proposals, 31/150
explicit abstentions; unlike V22/V23 continuous decoders it has no
guess on missing target. With zero vector assigned to abstention,
relative error .22667 separated/.18667 adjacent; conditional near-exact
values do not imply unknown reward-time inference. Spread worse on
adjacent pairs, no automatic promotion. Fixed recent retention bias
is strongly regime dependent; known synthetic target ages cluster
toward end of 128-tick panel. Need reward-time/age distribution shifts,
larger event density, true native batch/gate witness and owner
admission before testing replay writers. No G3 or language claim.

20 focused CPU tests (V18,V22,V23,V24). Monotone tick, mask mutation,
missing address and fixed capacity checks.

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_factor_credit.py tests/test_research_projected_credit.py tests/test_research_cascading_credit.py tests/test_research_delayed_credit.py
python tools/probes/deep_research_v_factor_credit.py --output-dir /tmp/v24
```

Sources: [CET](https://arxiv.org/abs/2506.14598) motivates avoiding
temporal superposition ambiguity; [optimal Kronecker-sum RTRL](https://proceedings.mlr.press/v97/benzing19a.html)
is a different low-rank gradient method. The factorization here
follows the observed native code and is not their algorithm.
Next V25: batched and transmission-gated actual native factor qualification
and calibrated time-density sensitivity; compare factor payload cost
to actual native total. Separate later research can investigate
train-only rank-adaptive compression of batch sums.
