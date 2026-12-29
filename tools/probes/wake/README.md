# Does an answer survive the change of waking state?

This opt-in CPU experiment extends the [SWR probe](../swr/README.md).
It keeps the two training orders, seed 1877, original physical gate and
selective replay. No production default or checkpoint changes.

[Results, verbatim answers and both complete logs](../../../reports/research/wake_stability/README.md)

The follow-up [conflict protection experiment](CONFLICT.md) compares
the same multi-state candidate with two ways of protecting prior answers.

## Design

1. Ask the same 16 questions after each family and before sleep. The model
   receives the prompt alone and generates freely with all 50,257 tokens.
   Score the exact word followed by learned EOS. The eight heldout questions
   use new nouns with familiar templates and never supply a teaching cue.
2. Collect training-only physical word and teacher-forced STOP pairs at
   ticks 720, 1,520 and 2,320. Roll back each observation. The middle sample
   has no companion free panel. At the two other samples check that its
   onset equals the free onset. Log missing events. Only complete pairs
   can teach. Require a complete final observation for every training key.
3. At 2,320 request NREM. Observe actual SWR admission and four nonzero
   writes within the first 500 ticks. Then enable the existing phase
   regulator. Fork at 1,999 NREM ticks. Each continuation runs the native
   transition first and writes at most once on entry to REM. All branches
   must have matching natural REM and wake transitions and replay receipts.
4. Evaluate at waking and again after 600 ordinary zero-input awake ticks.
   Keep the projector fixed. No later observations enter training, candidate
   selection or calibration. Verify final rollback to the pre-sleep owner.

## Four paired continuations

| Branch | Supervised fit | Stability correction |
|---|---|---|
| native | None, selective SWR and ordinary consolidation only | None |
| single | Last complete pair for each training prompt | None |
| multi | All available complete pairs per prompt | None |
| stable | Same projector as multi | One native decoder axis |

In each supervised condition the four confirmed items have weight 1.5
per position. Each other training item supplies a retention anchor of
weight 1. Divide that mass equally over the available states of the same
prompt. A larger bank changes the geometry while keeping total weight
fixed. Additional teaching observations and solving cost CPU time outside
the sleep clock. These conditions add supervision beyond the prior
SWR-only fit, which did not teach the other four items.

The weighted ridge solve (0.1) changes only the five supported columns.
Preserve their row mean in the targets and request a lead of 2.5 for
content and 4 for STOP. Cap movement at 75% of their original joint norm.
Try fractions from one to 1/32 by halving and then zero. Require every
positive last-state training margin to keep at least half its value
against the full vocabulary. Check again on the installed FP32 decoder.
The solve is a local supervised target, with no vocabulary restriction
during generation.

For the stable branch, subtract each latest training onset from earlier
onsets of the same prompt. Project those differences out of the span of
the latest word and STOP cues. The leading remaining right singular
vector defines the nuisance direction. Use the existing symmetric
decoder projection. This affects the inputs of all token columns and
leaves recurrent features intact.

Report raw drift, projected drift and **deployed drift** on eventful
free onsets. Deployed drift is the Euclidean distance from the input
actually used before sleep to the input actually used after sleep.
Projecting both sides can hide the cost of switching coordinates.

## Reproduce

Use the repository's process limits and one workload at a time. ROOT
contains the verified public files under data/gpt2. Supply fresh log
paths. On Windows run each workload through tools/limited_run.py.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.wake.run --assets ROOT --order AB --out wake-ab.jsonl
python -m tools.probes.wake.run --assets ROOT --order BA --out wake-ba.jsonl
python -m pytest -q tests/test_wake_stability.py
```

## Offline audit

The audit uses only the Python standard library. It accepts a fresh JSONL
log or a gzip archive and fails on interrupted experiments. The output
includes the identities of items correct at both post-sleep boundaries,
new losses, recovery among confirmed writes, and mean deployed distances
for the training and heldout groups.

```bash
python -m tools.probes.wake.audit reports/research/wake_stability/ab.jsonl.gz
python -m tools.probes.wake.audit reports/research/wake_stability/ba.jsonl.gz
```
