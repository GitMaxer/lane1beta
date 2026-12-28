# V37 — actual native idle interval compaction, component roundoff bounds

Started ~01:44 UTC. [Bullet Trains, ICML 2026](https://proceedings.mlr.press/v306/morrill26a.html)
uses associative scans and continuous event-time exact hard resets.
[EventProp on SpiNNaker2](https://arxiv.org/abs/2412.15021) and
[YANA simulation-to-hardware](https://arxiv.org/abs/2604.03432)
motivate explicit event cost and hardware qualification.
[Intel Loihi 2/Lava](https://www.intel.com/content/www/us/en/research/neuromorphic-computing.html)
and [IBM NorthPole cycle-accurate Validator](https://research.ibm.com/publications/the-northpole-validator-a-cycle-accurate-simulator-for-hwsw-codesign-of-a-prescheduled-neural-inference-accelerator)
provide distinct hardware/co-design context, not permission to
transfer hardware energy claims to CPU fixture.

Lane already implements native advance_idle. Do not invent another
idle scheduler or claim new optimization. Qualify actual existing
GenesisSynapse on matched disposable owner snapshots: n sequential
unit advance_time vs one public native advance_idle(n,per_tick_ms=1).
Warmup actual event, no neuron/organism tick is skipped in live code.
Ordinary, explicit resource-below-floor boundary and actual HetSyn
enabled, plasticity/weight decay on/off, n=1/2/8/32/128. Follow-up
actual native drive, USNeuronPool step and signed teaching, from
independently restored neuron state; local synaptic interval alone
(not full neuron physiology silence, whole organism or GPU).

For normal FP32 scalar exponential reservoir, ideal
x*=x0*exp(-n/tau). Unit roundoff u=2^-24, rounded per-unit decay
a32, coefficient relative error δ=|a32/a-1|. Relative bound
((1+δ)(1+u))^n-1 computed with log1p/expm1. Refuse subnormal
nonzero endpoint paths; normal monotonic magnitude ensures normal
intermediates. This bound applies only to scalar components,
not resource clamp, tau adaptation, full owner, network spikes
or future gradient.

3 fresh seeds,90 matched clone pairs,3078 actual sequential local
idle ticks vs90 native idle API calls (114 actual internal advance
calls due exact floor split). 450/450 measured scalar component
bounds passed. At n=1 all 18/18 full idle and subsequent owner
state digests exact; at n=2 floor split also6/6 exact. Total
24/90 full-state exact and 24/90 full post-teaching exact.
Remaining 66/90 refused exact parity despite 90/90 matching
next actual spike tensors. Max n128 drive difference 1.505e-6,
post-teaching weight 1.550e-6, eligibility 2.742e-6.
HetSyn trace max1.788e-6; actual tau, presynaptic silence age,
ISI EMA exact in tested silence. No inference of physical
timing/semantic equality from tolerances. No claim measured
performance advantage or safe skip. Existing native behavior
unchanged; no main release/G3/energy benchmark.

Two focused CPU tests (component bound, subnormal refusal, native
unit exact and floor/later bound).

    export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m pytest -q tests/test_research_idle_roundoff.py
    python tools/probes/deep_research_v_idle_roundoff.py --output-dir /tmp/v37
