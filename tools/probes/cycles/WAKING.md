# Adaptive waking memory protection

The training session owns a bounded bank of observed decoder inputs.
The organism still answers through its normal neural decoder. Neither
of the following paths reads a bank during inference or treats an
improvement on stored inputs as evidence of free recall.

## Continual learning and sleep

Use the [three-lesson](README.md) or [ten-lesson](RECONSOLIDATION.md)
runner. Both enable waking protection by default. It runs once per
lesson, including the first one, revisits and the final novel lesson.

1. Before the native waves, read the word and STOP margins of other
   families' training pairs collected on the immediately preceding
   wake. The bank admits positive complete free responses at that
   point. A missing, older or heldout pair supplies no trigger.
2. After the waves, rescore those exact inputs. Flag a pair when either
   position crosses from positive to nonpositive. This detects a change
   in readout weights. Drift in the input itself can still cause misses.
3. Collect the current lesson's free responses and any complete supervised
   captures. Premature first-token EOS is an independent trigger. Require
   at least one complete **current** observation of each new target.
   A silent response alone is insufficient. A previous visit cannot
   supply missing coverage.
4. Preview at most one protected daytime fit for both signals together.
   It uses the current bank, with uniform mass per prompt and no replay
   credit. Reject it if it cannot restore at least one flagged pair to
   positive margins on both positions or raise the word margin of a
   supported early stop. The existing projection guard applies to all
   stored positive margins, including the current lesson. Only checked
   columns are installed.
5. Continue ordinary awake dynamics, measure retention before sleep, then
   compute replay risk from actual free responses. The sleep update,
   subsequent wake and next lesson all inherit the intervention.

The first lesson has no old anchors. A lesson without a trigger leaves
the projector untouched by this controller. Native learning still runs.
A successful preview does not certify future free answers.

### Comparing the intervention

```powershell
python tools/limited_run.py --ram-pct 45 --ram-free-pct 55 --cpu-pct 50 --log wake.log -- python -m tools.probes.cycles.run --assets X:\public --order ABCBCBCBCD --seed 1877 --compare-wake --out wake.jsonl
python -m tools.probes.cycles.audit wake.jsonl
```

With `--compare-wake`, an installed interference correction **without**
a simultaneous early stop also gets a disposable untreated continuation.
Each branch must spend identical awake ticks with identical measured
physiology. Both get all seen questions at the pre-sleep point. The
untreated continuation cannot enter memory, influence the decision, or
continue into sleep. Its effect estimate is conditional on the previous
protected trajectory. For an independent trajectory use a fresh process
and the same seed with `--wake-policy early-stop` or `--wake-policy off`,
omitting `--compare-wake`.

The `day` record contains the original projector, prior and rescored
margins, coverage gaps, both triggers, the preview, skip reason and
actual end state. A preview with a skip is never an installed fit.
The audit reports `cycles[].waking` with pre-sleep successes on active
and older training questions, their denominators and heldout coverage.
Where paired panels exist, `gained` and `lost` compare the protected
branch to the untreated one. Missing observations have zero coverage.
The reader checks internal consistency, not a reconstruction of every
neural input. Restart snapshots bind the policy and control option.

## Native v19 and v20 trainer

The native trainer creates one `WakingMemory` for the whole spiking
training session. It survives epoch and sleep boundaries in that process.
Use `--no-waking-protection` for the original trainer. Isolated non-spiking
modules and evaluation never receive a repair. Callers driving individual waves can create
`memory = WakingMemory(core)` from `training.native.waking_memory` once,
then call `memory.train_wave(runtime, pairs, wave_idx, training_modules)`
on each synchronous wave. The trainer observes the native loop's
consumed learning credit for that call only. It restores the original
instance method even on failure. Do not share a training owner across
threads. The continual runner above makes its own lesson-level
decision and does not apply the native training guard a second time.

Native answers can have multiple tokens. Here the evidence comes from
supervised spiking updates, including EOS. Each successful complete
sequence must win against the entire registered vocabulary after the
wave. The session keeps at most 32 token positions, evicting whole
sequences in insertion order. It retains neither prompt text nor a
response lookup table for inference. Its temporary traces are excluded
from checkpoints. A restarted native trainer builds a fresh bank.

On interference the native guard adjusts only the columns of lost
targets. It projects the proposed change away from the span of current
decoder inputs, limits movement and checks current logits and margins.
It must restore a complete old sequence while keeping at least half
of every still-positive stored margin. The installed readout is checked
again. A rejection or failed install preserves the native wave update.

A wave that is asleep, frozen, incomplete, over capacity, repeated
within the same batch or missing real mesh credit cannot write an
extra repair. Check `waking_protection` in the training report for
coverage, installed repairs and per-reason skips. These are stored
training outcomes. Measure free answers independently for transfer.
