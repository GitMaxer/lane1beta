# V.76: bounded causal intrinsic feedback on real native neuron pool

Research-only. Primary sources: [Combined mechanisms of neural firing rate homeostasis](https://link.springer.com/article/10.1007/s00422-018-0768-8), equation 1 integral feedback; [Stability of neuronal networks with homeostatic regulation](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1004357); [Synaptic and intrinsic homeostasis cooperate](https://pmc.ncbi.nlm.nih.gov/articles/PMC5102317/). Existing Lane native comparator remains authoritative. No biological timescale/parameter claim.

V72 showed zero refractory blockers, too low event rates. Here fixed population rate estimator r←r+(1-exp(-1/50))(observed-r), bounded contiguously integrated error u←clip(u+.5(target-r),0,U). Gated variants observe input presence using causal 10-tick EMA; when below .05 decay command with tau10. Output applies only to **next** actual native step using existing vth_shift≤8mV or excitation scale≤5; no direct spike injection or changing the native threshold state by hand. Compare stock, fast ALIF, ungated shift, gated shift and gated gain with independent seeds1663,1667, bursty input/current, widths8/24/128. 400 warm,200 tail,200 withdrawal,200-return actual steps. Native comparator accounting checked. 60,000 native local steps, 3,200,000 cell-ticks, 23,545 spikes, 4,826 actual refractory-blocked events (unlike V72; caused by active higher drive regimes).

| Width / drive | Stock tail | Fast ALIF | Bounded shift | Gated shift | Gated gain | Target |
|---|---:|---:|---:|---:|---:|---:|
|8 bursty|.0075|.0222|.0122|.0122|.0103|.05|
|8 current|.0003|.0028|.0006|.0006|.0037|.05|
|24 bursty|.0065|.0152|.0095|.0095|.0106|.03|
|24 current|.0002|.0010|.0015|.0015|.0034|.03|
|128 bursty|.0063|.0132|.0093|.0093|.0100|.03|
|128 current|.0000|.0007|.0017|.0017|.0035|.03|

All arms below target all tail conditions; comparator shift mostly saturates (5–8 mV mean), and gain saturates near bound. No withdrawal spikes observed; fast ALIF mean return rates under bursty input .0806/.0639/.0616 exceed targets. Gated shift reduces return overshoot vs ungated or fast ALIF but does not restore target. Tail mean ATP minimum ~.967. Results argue that merely increasing feedback gain or removing refractory is insufficient; native adaptive compensation interacts with the external proposal. Need F–I slope/slow offset evolution and paired recurrent stabilization before promotion. No default parameter or production changes. No recurrent full organism rate-control claim.

`python tools/probes/deep_research_v_intrinsic_feedback.py --output-dir reports/research/intrinsic_feedback_v76`; unit tests `tests/test_research_intrinsic_feedback.py` 2 passed.
