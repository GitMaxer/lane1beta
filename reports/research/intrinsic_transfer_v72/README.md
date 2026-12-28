# V.72: native intrinsic adaptation versus absolute refractory bottleneck

Research-only follow-up to V63/V67. Sources: [Activity-dependent regulation of intrinsic excitability](https://www.nature.com/articles/nn0699_515), Nature Neuroscience 1999; [A structure-exploiting adaptive LIF neuron](https://www.nature.com/articles/s41467-025-60878-z), Nature Communications 2025; [Cross-homeostatic plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC12214931/). The implementation exercises existing Lane neuron dynamics, not a reproduction of these biological or learned-neuron models.

Two deterministic seeds, actual `USNeuronPool.step` for widths 8/24/128, three predeclared external drives, three arms: stock (ALIF tau 300, refractory 2), faster ALIF (tau 60), and no absolute refractory time (tau 300). 700 ticks each with 400 warm, 200 tail, 100 withdrawal. Capture actual native membrane comparator receipts; require emitted+refractory-blocked=supra and verify emitted count equals native spike tensor. 37,800 actual pool steps, 2,016,000 cell-ticks, 7,948 actual emitted and suprathreshold events, **zero refractory blockers**. No imagined spikes.

| Width | Drive | Stock tail rate | Fast ALIF | No refractory | Target |
|---:|---|---:|---:|---:|---:|
| 8 | intermittent AMPA | .0072 | .0153 | .0072 | .05 |
| 8 | sustained AMPA | .0047 | .0081 | .0047 | .05 |
| 8 | sustained current | .0003 | .0028 | .0003 | .05 |
| 24 | intermittent AMPA | .0052 | .0091 | .0052 | .03 |
| 24 | sustained AMPA | .0032 | .0051 | .0032 | .03 |
| 24 | sustained current | .0002 | .0015 | .0002 | .03 |
| 128 | intermittent AMPA | .0045 | .0072 | .0045 | .03 |
| 128 | sustained AMPA | .0036 | .0046 | .0036 | .03 |
| 128 | sustained current | .0004 | .0011 | .0004 | .03 |

Fast adaptation increases events but no mean reaches target; removing refractory time is exactly ineffective on these workloads. Positive mean voltage-to-threshold gap remains (~2.37–5.63 mV). Tail mean ATP remains ≥.977 across all arms. These are local pools with external drive, not recurrent-connectome or biological calibration. Next isolate bounded intrinsic comparator correction on independent drives while measuring withdrawal, ATP and overshoot; do not lower runtime refractory or globally shorten adaptation based on this evidence.

Reproduce `python tools/probes/deep_research_v_intrinsic_transfer.py --output-dir reports/research/intrinsic_transfer_v72`. Raw phase-wise records and aggregates supplied. No default parameter or production behavior changed.
