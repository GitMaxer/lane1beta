# Exact matched-drift native Mesh learning (detached W46/W47 qualification)

This controlled research fixture extends the fifth-wave delayed contact
qualification on local base `1a315fd`. The branch W46/W47 experiments
match a pre-normalization request, not the actual stored movement. Here
we match both the actual represented zonal movement and the actually
stored disposable ATP debit. It is not a production learner or a proof
of biological energy pricing.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.probes.zano_research.matched_delayed_learning
python -m pytest -q tests/test_zano_matched_delayed_learning.py
```

## Scientific contract

- Real native Mesh, fixed two-zone/18-population/two-contact geometry with
  both possible class destinations accessible to every source. Native
  recurrent topology is seeded and physically advances on every tick.
  Every independent episode constructs disposable fresh native Mesh and
  physiology owners; only accepted learned zonal weights carry across
  visits. Environment resets measured initial ATP, explicitly not
  continued metabolism or replenishment for free. Load is external
  fixture input, not a full native organism energy estimate.
- Actual cue pulse then later independent distractor pulses, 4/10/14/18
  physical intervals before teaching. Current actual native rounded
  contact trace, online mean history, fixed dual .85/.975, gated mean of
  fast residual trace, dual local chemical gate, and wrong-zone dual
  chemical sham. No teaching available during observation; recurrent
  reliability remains neutral and recurrent movement is withheld (no
  assigned payer). Teacher is a signed two-destination vector at reward,
  not a second answer projector or language decoder.
- Native writer is executed on a private clone, with independent
  bit-exact native writer equation and pre-normalization request mass
  <= .035, max scale 16. Proposal is distinct from actual stored
  movement. Both native row support and whole-row rejection preserved.
- Pairing is a benchmark intervention, not an online policy: first
  restrict each native projected two-contact row to its directional
  movement on a common exact FP32 grid (quantum 2^-20 per contact), with
  no overshoot of either native endpoint. Native normalized weights are
  **not** claimed bitwise equivalent to this grid settlement. Apply
  each zone's actual measured ATP and forecast reserve cap; take the
  minimum available number of quanta across active arms and the
  predeclared L1 cap .02. Deterministic largest-remainder apportionment
  preserves that same exact L1 movement for all nine active arms.
  Artificial price 32 per L1 movement, represented FP64 debit rounded
  toward payment and checked against the actual stored ATP remainder.
  Newly accepted grid weights and debit are installed only on another
  disposable native Mesh/physiology pair. No recurrent debit, no live
  owner/caller state, no added load charge and no physical joule claim.
- Two sequential six-cue tasks with three intentionally conflicting shared
  labels. Labels balanced exactly, random seed-specific assignments,
  balanced visits/zone, switching and 15% independently drawn wrong
  teaching in noisy-switching. Control arms: reversed history teaching,
  independent random teacher, physically cut cue (late distractors
  remain), exact zero teaching and trace-off. The latter two have
  zero movement by definition, not an impossible matched-energy claim.
- Evaluation uses separately seeded held-out cue jitter, novel
  combinations of seen/untrained distractors, both zones and chemistry
  conditions; no observations enter training. Conflicting shared labels
  score the *identical* native population patterns at both immediate and
  three-silent-tick horizons, and ties count .5. The primary balanced
  metric is A acquisition, B acquisition, and old A **unique** retention.
  Shared conflicting cue metrics reported separately; no simultaneous
  incompatible classification claim. These are familiar cue IDs with
  fresh input patterns, not new-role/language transfer.

## First pinned local panel

Seeds 71/83/97, all four regimes, four balanced six-cue visits per task
(48 visits total). 12 fixtures, 576 matched repeated visits, 6336 arm
episodes, zero non-eventful matched visits. All nine active arms per
visit had **identical actual represented zonal L1 AND actual disposable
ATP debit**, observed maximum debit difference zero. Across fixtures the
mean cumulative L1 was .2808963458, mean cumulative ATP debit 8.9886830648
(normalized sums over *independent reset episodes*, not one live pool).
6 focused tests passed; measured audit peak RSS 253872 KiB; tests
264452 KiB, one CPU thread.

| Arm | Balanced immediate accuracy | Balanced immediate signed margin |
| --- | ---: | ---: |
| Native last budget | .8449 | .001478 |
| Native trace history | .9039 | .004200 |
| Dual | .8941 | .002805 |
| History + local reliability | .9068 | .004317 |
| Dual + local reliability | .8912 | .002906 |
| Dual + wrong-zone reliability | .8895 | .002496 |
| Reversed teacher | .0961 | -.004203 |
| Random teacher | .4821 | -.000047 |
| Cut cue | .5203 | .000097 |
| Zero teacher | .5000 | 0 |
| Trace off | .5000 | 0 |

History beats native last-budget and dual margin in 12/12 paired fixtures
at the same exact stored drift and measured disposable ATP. Correct
chemically weighted history vs unweighted history mean margin differences:
reliable +.000750 (3/3 positive), inverted -.000495 (3/3 negative),
switching +.000110 (3/3 positive), noisy +.000102 (2/3 positive).
Correct dual chemical vs wrong-zone dual sham likewise changes sign:
reliable .004136 vs .002841, inverted .001440 vs .001907. Thus receptor
reliability is a useful context-dependent hypothesis, not a universally
beneficial multiplier. Cut cue preserves every cue-specific zonal row
bytewise; any incidental evaluation advantage is distractor coupling.
Zero and trace-off preserve all weights and evaluation exact.

This is evidence for a strong **history** baseline under this deliberate
paired learning intervention. It does not justify replacing the existing
trainer or physiology: no G3/checkpoint, learned decoder, live clock,
live recurrent payer, spontaneous chemistry policy, GPU, actual energy
model or independent language transfer. Production admission would need
a native training signal and matching actual drift without an oracle
pairwise cap or synthetic two-contact geometry.
