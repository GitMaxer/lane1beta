# Continual learning across three nights

See the [ten-night follow-up](RECONSOLIDATION.md) for selective retirement of old traces.

This opt-in CPU experiment starts one fresh Flat coincidence organism.
The carried branch learns four prompts per lesson, each with a one-token
answer and a learned STOP. It keeps all earlier learning, chemistry and
episode ages across the next lessons. By default there is no checkpoint input or save.
The standard training and inference paths remain unchanged.

[Measured results, interrupted runs and raw answers](../../../reports/research/continual_cycles/README.md)

## Protocol

* Use any permutation of A, B and C. Each family supplies two colors,
  two training nouns and two heldout nouns. The question contains the
  color. This measures constrained extraction and transfer to new nouns.
  Each evaluation uses free greedy native decoding over 50,257 tokens,
  no lookup, no n-grams, and no teacher. The result must be the exact
  word followed by EOS. Check owner equality around every observation.
* Measure the new family before exposure. Teach only its four prompts
  for three 120-tick waves. Record free acquisition on those four.
  Let the organism run ordinary awake ticks in 100-tick blocks until
  mean zonal adenosine reaches 0.39 or 3,200 ticks elapse. Test every
  seen family immediately before sleep.
* Retain the first complete training pair and up to two recent pairs per
  prompt. Each pair is two physical FP32 decoder inputs and their targets.
  Successful, positive-margin free answers provide intact word and STOP
  traces. For training failures or ties at acquisition and before sleep,
  use supervised capture on a rolled-back evaluation copy. This can
  revisit old training questions. Partial observations never teach.
  Repeated consecutive identical pairs add no weight. Store one best
  intact response per training question for measuring subsequent erosion.
* Also capture four **labelled** variations once per lesson. The noun
  in each template comes from the opposite template of the first lesson,
  so colors can share contexts across lessons. These extra supervised
  examples enter the fit only. They never enter native replay, risk
  estimates or scores. Heldout prompts are evaluation-only.
* Request sleep and condition the native SWR window lottery on observed
  erosion, including fresh and aged episodes. Do not write to chemistry
  or force an SWR. Enable the phase regulator after 500 NREM ticks.
  Require four distinct nonzero writes and training coverage for a fit.
  A missing training key vetoes the update. A missing variation is logged
  and left out. A skipped gate leaves the normal sleep path intact.
* Fork at NREM tick 1,999. Compare the same native sleep with and without
  an additional supervised projector fit at the NREM to REM transition.
  The fit uses the existing conflict projection, preserving half of
  positive margins and half of positive latest proposal margins. Each
  position receives unit mass, or 1.5 for a confirmed SWR write, divided
  among that key's observations. The third night also tests only the
  latest complete pair per key, keeping the shared variations and mass.
  Compare identical sleep and replay receipts. Only the history branch
  continues. Controls estimate the incremental effect **that night**,
  conditional on the same earlier interventions.
* After each natural wake, test all seen prompts. Feed back only successful
  positive-margin training pairs from the history branch. Test again
  after 600 ordinary awake ticks on the final day. Roll back to the
  initial state only after the entire trajectory.

## Reproduce

Use the repository's Windows resource guard for physical runs. Supply
a directory containing public GPT-2 assets under data/gpt2. The runner
checks their SHA-256 values and creates a new log exclusively. Run heavy
jobs sequentially and separately from tests.

```powershell
python tools/limited_run.py --ram-pct 45 --ram-free-pct 55 --cpu-pct 50 --log cycles.log -- python -m tools.probes.cycles.run --assets X:\public --order ABC --seed 1877 --day --out abc.jsonl
```

## Optional waking correction

The command above includes `--day`. Omit that flag and choose a new output file to disable the correction. When the measured first
decision on at least one new training item is EOS, apply a single
supervised correction before the ordinary awake interval. Require a
complete physical pair for each new target color. A silent onset alone
does not trigger this. Use only the bank already collected at that point,
including prior training traces and excluding the new shared contexts,
which are still in the future. Assign uniform per-prompt mass. Daytime
correction cannot claim replay credit. Evaluate on all seen questions at
the usual pre-sleep point. Earlier correction can change later native
training, selective replay and how many teacher captures are needed.

For a standard-library audit, run `python -m tools.probes.cycles.audit abc.jsonl`.
The reader also accepts gzip logs. It reconstructs risks using the whole
training history, checks the previous wake, episode ages, automatic
replay windows, callbacks, accepted pairs, active vocabulary, weight
budgets, reported decisions and final rollback. It cannot recompute
neural activations from digests. Older traces keep their feature and
target identities but must be rescored against the current projector.

## Recovery after the shared fork

At tick 1,999 of NREM, compare mean ATP to the existing wake threshold.
If below it, reduce the current phase regulator's excitatory conductance
multipliers and firing-rate target to a quarter during ordinary sleep.
This changes inputs to the cortical step. All spikes, currents and calcium
costs are still measured. Explicit replay and wake ticks are exempt.
The earlier calcium-pump trial failed to reach REM.

If and only if this attenuated native control runs out of sleep ticks
without waking, log the failed state and retry once from the same fork
with an additional transient −6 mV excitability shift. Freeze the chosen
policy before measuring any answers. The three branches must agree on
the recovery trajectory. Every continuation has the original 4,096-tick
budget including its shared prefix. No direct energy, transmitter, clock
or phase writes are used.
