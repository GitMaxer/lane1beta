# Exact-matched actual native W47-style metaplasticity controls

This explicitly detached extension of the matched delayed learning audit
uses the Wave47 ideas at research tip `19da38ee840860c3147c8221c867e850a004fa96`.
It is not the original branch controller and cannot be invoked by the
runtime or trainer. The original branch reports pre-normalization request
mass, while this experiment matches represented accepted zonal movement
and actual stored disposable ATP debit.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.matched_delayed_learning --adaptive-panel \
   --seed 4703 --seed 4709 --seed 4721 --seed 4723 --seed 4733 --seed 4751 --repeats 6
python -m pytest -q tests/test_zano_matched_delayed_learning.py tests/test_zano_matched_metaplasticity.py
```

The five extra arms are fixed strong history protection (.8), fixed soft
history protection (.2), soft history with bounded source-key remap,
selected-only adaptive without protection, and adaptive with measured
retention-loss protection/remap. The selection sees only duration and
first active input local transmission gain relative to later spike-mass
weighted gain; no task ID, teacher, environment flag or evaluation data.
Six bounded contexts, four arms (two in neutral), every second context visit
a possible probe, maximum 32 probes per context, minimum two observations
per arm, refresh every eight, selected EMA .30 and hysteresis .00015.
History is incumbent until observations qualify a switch. Only the chosen
actual matched update's native before/after training cue utility is
observed, with optional old observed training anchor retention penalty.
At most three native evaluation replays per probed visit; no alternate
learning or held-out information. At most 16 old anchors and 32 remap
keys; no owner copies retained by controller. Remap uses observed first
sparse source/zone and actual supplied teaching sign only at reward. Two
consistent contradictory teaching values confirm, single contradiction
temporarily softens but cannot confirm. Consensus accumulates actual
accepted contact deltas only; recurrent eligibility and payer unchanged.

The same deliberate post-native exact-grid paired cap is shared by the
14 active arms; both no-credit controls are separately exact zero.
The paired cap is an experimental intervention, not an available
online oracle. Fresh episode ATP reset and learned weights crossing
episodes are controlled fixture operations, not a continuous organism.
No G3, GPU, actual physical energy, native trainer, or default learning
policy activation.

## Independent predeclared second panel

Six independent seeds (listed above), four regimes and 72 repeated
training visits per case: 24 fixtures, 1728 matched visits, 27648 arm
episodes, zero zero-budget visits. Every active arm at every visit
has exactly equal actual represented zonal movement and stored FP64
ATP debit; max observed difference in debit 0.0. Across cases, mean
cumulative movement .4300211271 and normalized debit 13.7606760661
over independent reset episodes. Ten combined focused CPU tests pass;
peak audit RSS 260500 KiB, tests 264560 KiB, single thread.

| Arm | Balanced immediate accuracy | Balanced immediate margin |
| --- | ---: | ---: |
| Native last budget | .8255 | .001941 |
| Native trace history | .8872 | .006126 |
| Dual | .8628 | .004042 |
| History + local reliability | .8793 | .006372 |
| Dual + local reliability | .8507 | .004214 |
| Dual + wrong-zone reliability | .8692 | .003548 |
| Fixed protected history | .8362 | .006431 |
| Fixed soft history | .8767 | .006207 |
| Fixed soft remap | .8805 | .006210 |
| Adaptive without protection | .8979 | .006040 |
| Adaptive full | .8947 | .006107 |
| Reverse teacher | .1123 | -.006128 |
| Independent random teacher | .4931 | -.000024 |
| Cut cue | .4829 | -.000107 |
| Zero teacher | .5000 | 0 |
| Trace off | .5000 | 0 |

History margin exceeds native last-budget and fixed dual in all 24
independent fixtures (36/36 combined first and second panels) at equal
actual drift and stored debit. Gated history exceeds history margin in
18/24, with negatives in all six inverted-chemistry fixtures. Fixed
strong history protection raises margin in 24/24 but materially reduces
accuracy; it preferentially resists genuine contradictory remaps too.
The full adaptive controller vs history mean margin differences by
regime: reliable +.000539 (6/6 positive), inverted -.000480 (6/6
negative), switching -.000056 (3/6 positive), noisy -.000080 (3/6).
Small aggregate accuracy increase does not establish superior margin
or robust policy. Each adaptive mode performs 2448 genuine training
probe replays, max 16 anchors; measured mean training wall-time ratios
to history 1.091 (unprotected) and 1.086 (full), including disposable
fixture setup and matched settlement but excluding external held-out
scoring. Measurements are not whole organism performance claims.

Noisy remap exposes a concrete failure: 47 confirmations versus 36 in
each clean regime. Fourteen were before the true task change or on
never-conflicting cue IDs, and two confirmed a demonstrably wrong
supplied teacher. This bounded release is not a robust semantic
remapping mechanism. Source-cut cue rows remain bytewise unchanged;
zero/trace-off retain all weights and eval exactly. Current conclusion:
history is a strong baseline, local reliability and consensus are
conditional hypotheses, and adaptive selection/remap remain research
only. No activation.
