# V63 — actual native E/I recurrent two-pool cross-homeostasis falsification

02:36–02:43 UTC (source review and implementation, actual panel
02:42–02:43). [Maryada et al. Nature Communications 2025
cross-homeostasis, Eq.1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12214931/).
Native local USNeuronPool 24 E, 8 I, four signed GenesisSynapse
populations, previous actual spike drives, GABA magnitude from
negative native weights, each actual native synaptic clock.
Native intrinsic threshold homeostasis retained. Research
only class-magnitude changes following actual mean rates,
cross error uses opposite population as paper; self homeostasis
control uses own post target, native inhibitory iSTDP and
fixed control. No reproduction of mixed-signal chip/network,
rates here dimensionless per-tick fractions, no chip claim.
Sign/mask/fast unchanged tested. 3 seeds×weight mismatch
(0.5–1.5 factors)×4 arms, each1260 local circuit ticks,
60480 native neuron pool steps,120960 native synaptic clock
ticks,124338 measured changed weight entries across updates.
Train .22 intermittent conductance, holdout .35 then zero.

Target E=.03,I=.05; actual training tail rates:
| condition | fixed E/I | cross E/I | cross target absolute error |
|---|---:|---:|---:|
|ordinary|.00054/.00324|.00062/.00324|.07614|
|mismatch|.00123/.00394|.00123/.00394|.07483|

All arms far below target, all18/18 windows per arm/regime
silent after drive withdrawal. Native iSTDP nearly identical
to fixed, self and cross difference tiny despite actual
weight updates. The low drive/native intrinsic dynamics
do not establish an inhibition-stabilized regime. Thus not
evidence against paper or proof of native self-sustaining
balance; need independent active-drive calibration and fresh
stress test with matched actual rates before judging rule.
Two focused tests, no production activation.
