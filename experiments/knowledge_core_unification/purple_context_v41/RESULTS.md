# P41 — actual native comparator localizes missing onset spikes
Three fully qualified fresh A144 owners: 6,168 physical ticks,
775 actual scored SLL updates, 168 native free calls, 4 actual
neuron component tests PASS. All prior six-wave/held panel
receipts exact; exposed 2963 dose also matches P40 all pre-Mesh
and physiological scalar receipts. All 48/48 stock vs cap1
first windows have exact complete comparator telemetry parity.
An initial observer refused the owner's wrapped method; its
failed arms are excluded. Corrected observer explicitly observes
the pinned native class code while preserving the original
instance call path. Fresh smoke checked 16/16 exact prior native
initial outputs/receipts and 384 active pool-ticks, then all
three full A144 arms passed. Smoke and failed runs excluded
from these totals.

## Actual comparator, first token, no new learning
At 20 initially silent queries (16 exposed seed2963 dose + 4
independent seed2971 dose), there are zero actual supra-threshold
comparisons and emitted spikes during the four native onset
ticks. No refractory or metabolic output block accounts for
those missing events. These are aggregate active-zone cell-tick
observations; they do not track the identity of every cell across
route changes.

| Cohort / tick | Active cells observed | Maximum actual soma-minus-threshold mV | Mean gap mV | Equilibrium above threshold | Raw supra / emitted |
|---|---:|---:|---:|---:|---:|
| 2963 silent, 1 | 8192 | -3.7542 | -6.2494 | 0 | 0/0 |
| 2963 silent, 2 | 8192 | -2.9399 | -4.3153 | 0 | 0/0 |
| 2963 silent, 3 | 8192 | -1.6939 | -2.7376 | 429 | 0/0 |
| 2963 silent, 4 | 8192 | -0.2803 | -1.4558 | 3728 | 0/0 |
| 2971 silent, 1 | 2048 | -4.8977 | -8.9723 | 0 | 0/0 |
| 2971 silent, 2 | 2048 | -4.5334 | -7.1600 | 0 | 0/0 |
| 2971 silent, 3 | 2048 | -3.2249 | -5.4308 | 0 | 0/0 |
| 2971 silent, 4 | 2048 | -1.6828 | -3.9021 | 0 | 0/0 |

On the extra native continuation window, exposed 2963 produces
1,443 real spikes on its first continuation tick, and 2,556
over the full window. Independent 2971 silent subset doesn't
cross until the fourth continuation tick, then 55 actual spikes.
No refractory/metabolic output block on these crossing cohorts.
All native emitted scalar counts matched the real zone-frame
events. The actual somatic update equaled its exact-step
expression (max residual zero), not an offline simulated replay.

For 2963 silent, mean basal voltage goes -27.65→-18.31 mV over
the initial four ticks while effective basal input conductance
stays near 1.97 and somatic inhibition is zero. Mean soma rises
-63.41→-58.65 mV with effective threshold near -57.17. 2971
silent begins more negative at basal -35.41 mV vs -25.78 mV on
its eventful subset; basal conductance ~1.99 on silent versus
~2.00 on eventful at the first tick. Somatic inhibition zero in
silent first windows, and metabolic conductance comparable;
healthy 2971 stock has substantial somatic inhibition but
actual spikes already at the first tick.

This is strong evidence for an onset integration/voltage latency
bottleneck, not insufficiently active route or output veto.
The exposure state differs by seed and by query. A fixed
equilibrium-crossing interpretation is not enough on 2971
silent, where equilibrium remains below threshold in the initial
window. No claim that basal kinetics alone explain all cases;
P42 tests their causal role without adding ticks or amplitude.
See [RESEARCH.md](RESEARCH.md) for primary neuroscience context
and the native local bound. No default, GPU, common/main changes.
