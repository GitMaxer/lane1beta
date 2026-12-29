# Stage133 — single-tick, phase-specific native PYR inhibition relief

## Actual result

Two controlled fresh-process replays of the exact Stage132 phase source,
seed2453, 4×256 native CPU, full 50,257 GPT-2 BPE vocabulary. Current
runtime 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71
at stock checkout d8bce5d6c5147b59b21cd331584a1efc85435c44. Both exact
40 free + 20 genuine teacher STOP historical receipts, train 496 ticks
and 94 updates each; historical whole-process digest differences retained
explicitly. Exact within-process owner/W/bank/clock rollback throughout.
No learned weights changed by interventions. Two runs terminal COMPLETE,
160 free observations +120 actual teacher STOP, 3264 evaluation ticks,
992 real training ticks, 188 updates. Guard peak RSS: AHP746.3 MiB,
Ado707.0 MiB, exit0. All cases preserved, no fitted heldout.

| Actual intervention | Joint free continuation event /16 | Joint free exact+EOS /16 | Joint true teacher STOP /16 | Free heldout joint exact /12 | Median free joint PYR peak (cells/zone/tick) |
|---|---:|---:|---:|---:|---:|
| Unchanged proper native baseline | 0 | 0 | 0 | 0 | 0 |
| AHP 10% remaining conductance relief, tick4 | 16 | 8 | 16 | 6 | 67 |
| Somatic Ado 10% relief, tick4 | 16 | 8 | 16 | 6 | 35 |
| AHP same relative relief, tick1 | 0 | 0 | 16 | 0 | 0 |
| Somatic Ado same relative relief, tick1 | 0 | 0 | 0 | 0 | 0 |

All 4 intervention modes expose all 40 per-mode free/teacher examples:
two actual routed PYR pool steps each (320 actual pulse pool steps).
All 320 have exact pre-pulse input and recorded membrane-state hashes
relative to corresponding same-owner baseline, identical first four
route ticks. All free first decision receipts/actual first physiology
and all teacher first physical receipts unchanged. Actual continuation
presented input/query/prefix identical within each paired read. Only
one physical tick of first continuation window changed; no new window,
forced spike/event, output ID or target-specific code. Ado is strictly
somatic receptor-input relief in PYR (restored immediately), not general
chemical or A1 gain manipulation. The same 10% is relative, not
conductance/dose-matched across mechanisms or phases.

Late AHP increases actual per-pool best comparator margin median
+0.58038mV (free joint), late Ado +0.30312mV. Free maxima go from
−0.07336mV baseline to +0.50727 / +0.22972. Actual teacher STOP
margin median becomes +0.54601 / +0.26965 (baseline −0.03314).
Both late arms complete joint continuation in four real ticks, down
from eight silent ticks. Actual teacher STOP changes from 0/16 to
16/16 EOS; all 16 free joint outputs now terminate with learned EOS,
but only 8 supplied the correct first content before the intervention.
Heldout 6/12 exact, not 12/12: the unchanged initial content is
always blue and opposing role pairs still fail joint correctness.
No loss of the three exact standalone free answers, no recovered
standalone teacher STOP (four existing eventful wrong-token cases).

## Timing and physiological load

Early AHP gives **no free joint recovery**, despite actual +0.55135mV
median margin shift at pulse time (far below threshold there).
It nevertheless recovers all 16 genuine teacher STOP with only four
median peak PYR spikes at the later physical crossing. Early Ado
recovers neither type. This isolates a timing-dependent difference
between actual free and teacher conditioning; a teacher-only endpoint
would falsely imply free recovery for early AHP. Both late interventions
work despite unchanged routing. This establishes that limited
physiological inhibition relief is sufficient to rescue this fixed
joint continuation boundary; it does not establish a unique upstream
root cause, universal AHP/Ado mechanism, or whole-organism stability.

Late Ado is the more economical **candidate** here: same output
benefit, median free joint total PYR spikes 35 vs 87 for AHP, median
teacher joint total 26.5 vs 119, median free peak 35 vs 67. But both
raise peak in already eventful standalone reads (baseline median79.5,
Ado132.5, AHP159). Do not apply globally on every continuation.
Peak spike counts are a bounded synchrony proxy, not a proven energy
or stability metric. Need a measured eligibility/near-threshold guard,
smallest useful dose on physically exposed zones, and independent
seed/scale/retention tests. Prefer bounded adaptive local Ado/PYR relief,
not blindly setting a fourth-tick policy or forcing EOS. Keep distinct
role-source geometry / identity-learning problem in parallel.

## Reproduction

From exact stock checkout, with PYTHONPATH set to checkout root, CPU
threads fixed to one and public BPE assets:
```sh
python /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-single-pulse/probe.py --assets /path/to/assets --arm phase --mechanism ahp > ahp.jsonl
python /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-single-pulse/probe.py --assets /path/to/assets --arm phase --mechanism ado > ado.jsonl
python /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-single-pulse/audit.py /path/to/results /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-physiology/results/phase-main.jsonl.gz
```
Include actual guard stderr as ahp.guard and ado.guard; audit supports
gzip input. Probe-only disposable intervention, no core/default changes,
no private checkpoint. PR #65 remains research draft. summary.json
contains per-mode/pair exposure, exact initial and state/input control,
behavior, spike loads; results/ holds full compressed native receipts.
