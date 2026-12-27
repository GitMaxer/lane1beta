# Delayed native contact credit and measured disposable ATP settlement

A bounded W25–30/W46 research fixture, based on main `a1666d0` and the
research ideas in `b3b7f28` (Wave46) and `396888b` (native admission).
It accepts no external Mesh, live physiology, trainer, checkpoint or
callback. It uses the real native `CorticalSynapticMesh.integrate` and
`learn`, and the real `OrganismPhysiology.advance`. Default paths do not
import this module.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.delayed_credit
python -m pytest -q tests/test_zano_delayed_credit.py
```

Actual native contacts, clock-aligned ATP/ADO/load and receptor snapshots;
one two-zone pulse followed by 0/12/32 zero-input physical ticks. Native
recurrence is *not* falsely cut during silence. Three seeds, independently
reversed initial local ATP levels, and no-pulse controls. Both signs of the
same external credit and exact zero are tested against independent cloned
owners. Receptor gain at reward comes from the actual bundle; local NMDA
not supplied by this isolated physiology owner, so native default 1.0.
Only native rounded trace increments after the .85 decay are observable:
the fixture cannot recover saturation-hidden events.

Native last trace (unmatched), native last budget, history mean budget,
dual fast .85/slow .975 trace, dual with event-time local ATP/ADO
reliability, and trace-off sham share the same final signed teaching and
reward-time receptor sample. Recurrent reliability is expressly neutral
(no attributed zonal payer). Bounded modes use actual FP32 pre-normalization
L1 <= .035 with max scale 16; the real native writer is independently
checked against the pinned native expression including vacancy support,
whole-row rejection, clipping and normalization. Native actual L1/L2 and
unassigned recurrent L1 are reported separately.

The second, **hypothetical** budget layer prices only eligible zonal rows
after native writing (not recurrent or untouched/rejected rows), using
exact represented binary rational L1. The native threshold and prior
load forecast reserve bound the price, rounded conservatively. A finite
feasible convex interpolation is installed on a second disposable Mesh
copy, and its measured stored movement and the actually stored debit on
a second disposable physiology copy are checked. Price 500 is deliberately
large to force the cap, not measured bioenergy, physical load, FLOPs,
or a utility optimum. No original owner receives a change, extra load
charge or debit; no persistent policy or new physiology is installed.

## Local result

27 fixture windows, 486 paired/control native learning arms, 9 tests pass.
Peak RSS of audit 253096 KiB; tests 262792 KiB. No G3 or GPU. Mean absolute
positive-feedback zonal contact delta over six eventful cases per delay:

| Delay | Native last | Native budget | History | Dual | Dual reliability |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | .000750005 | .012000024 | .012000024 | .012000024 | .011489868 |
| 12 | .000106692 | .001706898 | .005409837 | .007426143 | .007110476 |
| 32 | .000004113 | .000066161 | .002412856 | .004283130 | .004101038 |

All source-cut, zero credit and trace-off arms are exact zero; signs
reverse the measured contact change. Swapping the measured initial local
ATP levels changes the winning zone and hence the actual payer. Reliability
attenuates rather than increases the raw proposal in this particular
fixture. The artificial price cap removes the dual advantage at delays
0 and 12: native-budget and dual both settle approximately .000750
contact movement. At delay32 native-budget settles .00006616 versus
dual .00075024; their ATP debits are .06616 vs .75024, so they are not
matched for actual energy or weight drift. This is a delayed sensitivity
control, not improved learning, forgetting, speech, task transfer or
evidence of a calibrated metabolic mechanism. Real trainer credit,
recurrent payer attribution, independent conflicting-label tasks, matching
actual settled drift, actual energy model, full G3/GPU gates and robust
learning utility remain outstanding.
