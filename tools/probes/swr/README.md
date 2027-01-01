# Which memories enter hippocampal replay?

An opt-in CPU experiment on the integrated Flat / Lane 1 organism. The
default runtime has no dependency on this directory. All observations come
from a fresh 4 × 256 organism, Coincidence SLL and the public GPT-2 BPE files.
The probe never opens or writes a checkpoint.

[Results, verbatim answers and both complete logs](../../../reports/research/natural_swr/README.md)

## Protocol

Use seed 1877, first AB then BA. Each family receives three 120-tick waves
of native learning with full language windows. Both orders use the same
two templates, four training questions and four heldout questions per
family. No compensating projector policy is used. Compare branches within
each run because earlier work used a different training schedule.

1. Collect native free responses with all 50,257 tokens available after the
   first family and again after both. Compare immediate requested sleep
   against sleep after 1,600 ordinary zero-input awake ticks restored from
   the same state. Keep standard learning scopes and check each physical
   clock. The delay was chosen from an earlier observed wake trajectory.
   Compare the first 500 physical NREM ticks in each case and roll back
   the early window without testing for wake. The sleep opportunity is
   scheduled. **SWR admission must be endogenous
   on an actual NREM tick.** Neither transmitter, pressure, threshold nor
   clock is set by the probe. An attempt at the request boundary is ineligible.
2. Before delayed sleep, ask the questions again under evaluation rollback.
   For a trained prompt with previous exact word plus learned EOS, choose
   the historical success with the strongest weaker margin. Score loss
   of either decision as 1, reporting silence separately. Otherwise use the
   larger fractional drop in word or correct-prefix EOS margin, clipped
   to [0, 1]. A never-acquired item and an unchanged success have zero risk.
   Never use a pre-training response for the second family or a heldout
   result for prioritization.
3. Match stored episodes by the full prompt and terminal token sequence.
   At the original hippocampal preflight, enumerate the window the native
   automatic direction would produce from each start. Compare the native
   prior with that prior conditioned on maximal mean window risk. Preserve
   prior odds on ties, zero probability for unsupported starts, sampling, temporal
   order, replay width, callback, decay and write rules. A contiguous
   window can include stable neighbors. Neither policy edits the stored
   errors. The wrapper is scoped to the disposable owner.
4. Verify each callback against the bound payload and record real changes
   of the apical SWR matrix. Apical content margins are a diagnostic over
   the active dendritic vocabulary. Score free generation separately after
   the complete NREM → REM → awake trajectory.

   After the first 500 unmodified NREM ticks, use the existing optional
   SCCO `phase` regulator on both policies until wake. It changes conductance,
   firing-rate targets and ordinary tagged cortical replay eligibility, while
   preserving measured load and physiological thresholds. It is never active
   during admission of the measured SWR. Observe the remaining native sleep
   budget once without regulation from the identical post-SWR snapshot.
   Record the actual terminal state even if wake is not reached. Only the
   fully recovered regulated branches enter the paired free comparison.
5. For each policy fork the same NREM state just before minimum REM onset.
   One continuation stays native. Its paired continuation adds a supervised
   SLL fit after the stock NREM → REM callback, restricted to episodes
   actually written and backed by both physical teaching positions. The
   cue bank is pre-sleep, training-only and includes teacher-forced STOP.
   All other training positions can veto a fit but cannot enter its loss.
   Fit on CPU with frozen unsupported columns and all competitors, ridge
   0.1, at most 40 iterations. Cap the step at half the supported-column
   norm. Test fractions 1 through 1/32 by halving, then zero. Require every
   positive training margin to keep at least half its prior value using
   single-row FP32 scores. The optimizer diagnostics describe the uncapped
   proposal. Report applied movement and actual installed margins separately.
   Additional teaching and fitting costs are outside the sleep clock.

The primary comparisons are confirmed SWR admission, fraction of at-risk
memories replayed, active apical changes, free recoveries and newly lost
answers. Keep heldout questions separate. A favorable selection score by
itself only shows that the policy selected what it was designed to select.

## Run

Use the repository's process limits, one heavy run at a time. ROOT must
contain the verified public files under `data/gpt2`. Use a fresh output
path for each run.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.swr.run --assets ROOT --order AB --seed 1877 --out swr-ab.jsonl
python -m tools.probes.swr.run --assets ROOT --order BA --seed 1877 --out swr-ba.jsonl
python -m pytest -q tests/test_swr_retention.py
```

### Audit without training

The standard-library audit reads either plain JSONL or gzip. It checks the
training chronology, decisions and their prefixes, replay probabilities,
actual callback sequence, transfer limits, wake transitions and rollback.
It recomputes which previously acquired training items were lost, which
received writes and which returned after waking. The probe preserves a
partial log on a failed run. The audit requires a terminal record.

```bash
python -m tools.probes.swr.audit reports/research/natural_swr/ab.jsonl.gz
python -m tools.probes.swr.audit reports/research/natural_swr/ba.jsonl.gz
```
