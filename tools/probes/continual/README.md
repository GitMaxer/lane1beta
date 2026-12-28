# Sequential learning in a disposable Flat

This opt-in CPU experiment asks whether a second skill can be acquired while
the first one survives. It uses the two short lexical families of
[issue 44](https://github.com/GitMaxer/lane1beta/issues/44), seed 1877, stock
4 × 256 Coincidence SLL and all 50,257 GPT-2 BPE competitors. No checkpoint is
loaded or written. Nothing imports this package on the live path.

## Fixed protocol

Each process constructs a fresh owner. A is tan/red and B is blue/pink.
There are four train and four heldout prompts per family. Within each family
both training and heldout objects occur with both colors. Heldout changes
objects within the same two templates. It cannot certify transfer to a new
grammar. Each wave is three repetitions of two balanced pairs. The AB order
matches the historical balanced schedule. BA keeps the very same per-family
sequences, including which color comes first. The global wave number advances.

Run A and B alone or as the first halves of AB and BA. The first three waves
always use the original online rule. Both groups are measured before any
training and after **every** 120 training ticks. The second stage is measured
even if the first one fails. A non-awake transition or incorrect physical dose
ends with an explicit abstention. Each evaluation checks real decisions, the
full vocabulary, physical windows and runtime digest restoration. The targets
are used only for scoring during free generation.

Run one CPU process at a time with the repository dependencies. Give the
public GPT-2 assets as ROOT/data/gpt2/vocab.json and merges.txt. The probe
checks both hashes before creating Flat. On Windows use the resource wrapper
from AGENTS.md around each native run. Each log must be a new path.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.continual.run --assets ROOT --order BA --policy stock --out ba.jsonl
python -m tools.probes.continual.run --assets ROOT --order AB --policy compensated --transfer --out ab.jsonl --stock-out ab-stock.jsonl
python -m tools.probes.continual.audit ba.jsonl
python -m tools.probes.continual.audit --paired ab-stock.jsonl ab.jsonl
python -m pytest -q tests/test_continual_flat.py
```

For direct policy comparisons, repeat each order with the same seed across
policies. Comparing BA stock against AB compensated alone confounds the order
and the update rule. Compare an individual family at 120/240/360 ticks against
the same family trained first. The clock age differs across stages.

## Exact comparison and wording transfer

Use `--stock-out` with a protected policy for a common first stage. This costs
one extra full in-memory runtime snapshot. Both exclusive output files record
the **same** initial panel, first three waves and evaluations. Count this prefix
only once for compute or sample size. The protected continuation runs first.
Native transactional restore then returns to the shared boundary. Its complete
runtime digest, clock, projector and vocabulary must all match before stock
can continue. No model file is saved. Elapsed time in either log starts at
process launch, so the second log includes time spent in the first branch.

`audit --paired` checks both complete logs plus the seed, order, assets, Torch
version, panel, source, full first-stage decisions, credit targets, frames,
update norms and restored runtime digests. It rejects different runtime
hashes, even if every visible answer matches. Independent processes can
include different wall-clock metadata in the full export. Content IDs in
`changes` identify gains and losses at each equal training dose.

`--transfer` adds a final 16 generations for the eight heldout items. For
each, keep the same object and color and swap the two known templates or use
one previously unseen question. Check BPE distinctness without warming the
owner's tokenizer cache. The original, swapped and new responses remain
separate. No transfer prompt enters training or reference selection. This
is a narrow test of wording sensitivity on explicit color copying.

## Projector-only experiment within the protected training scope

* **stock** keeps the ordinary training updates throughout.
* **hard** follows the projection and redundant STOP control in
  [092c77f](https://github.com/GitMaxer/lane1beta/tree/092c77f61548797f0239152927bd2da596ac1f10/tools/probes/ca3_fix/results/nested-stop-credit).
  All three protected modes inhibit E/T, Mesh and router updates during
  second-stage training, check their weight digests and leave other native
  learning active. If the bound eventful EOS lesson already predicts EOS,
  only its W update is skipped. There is no inference-time suppression.
* **adaptive** keeps the residual direction orthogonal to the span of real
  first-stage train reads. It also tries fractions 1, 1/2, 1/4, 1/8, 1/16,
  1/32 and 0 of the parallel component. Only positively ranked first-stage
  training decisions at the stage boundary are protected (strictly positive
  target margin). Every such row must retain at least half its original
  full-vocabulary margin. The floor is fixed across all three waves.
* **compensated** uses the same search with residual multiplier
  `min(4, ||read||² / max(||residual||², 1e-12))`. This asks whether recovering
  part of the immediate score change helps. The step size can increase.
  Compare the measured norm budget as well as the physical dose.

All four policies consume the actual native forward receipt. For the three
protected variants an instance-scoped wrapper temporarily disables the
projector writer, lets native SLL compute its entire upstream credit, then
uses the resulting native error in the original SGD writer. No module-level
patch or alternative decoder. The adaptive modes stage rounded FP32 proposals
in reusable scratch and check all columns before installation. If no proposal
passes, the W step is skipped and recorded. A failed runtime operation
invalidates the disposable run. Only a terminal complete record is admitted.

The fixed-row test uses batched FP32 scores, which can differ numerically from
single-vector decoding. It cannot guarantee stability on future reads or any
heldout row. The half-margin floor, grid and compensation cap are experimental
choices. Evaluate through native generation including EOS. Count silence
separately. Report exact retained identities, newly correct identities, raw
answers and train credit versus actual W writes. The provisional per-endpoint
screen requires 8/8 first, then at least 6/8 retained and 6/8 newly acquired
including 3/4 heldout in each. It never authorizes release. Independent seeds,
other templates, matched step cost, sleep and durable restore remain separate.

For a short Markdown table, pass `--table` to the audit. It cross-checks the
raw choices at every observed position, including termination, against the
ordered vocabulary and physical trace. The JSON report lists the old cases
whose first decoder input changed since the end of stage one. A feature hash
detects a change but gives neither its magnitude nor its cause. See the
[measured trajectories and raw logs](../../../reports/research/native_continual_margin/README.md).

## Age control

For a single family, `--idle-first` advances the real integrated organism by
360 awake ticks with zero external input before the first lesson. The probe
checks each clock transition, disables learning in the core, life and SLL,
turns off hippocampal learning and checks E/T, Mesh connections, router and
projector hashes across the interval. Any phase change, missed tick or
monitored weight change invalidates the run. There is a separate idle360
panel, then three ordinary training waves numbered 4–6. Compare against
the same family trained first and second. Zero input can still cause native
activity and adaptation. This controls elapsed ticks and lesson exposure,
without assuming identical physiological histories or synapse-wide stasis.

```bash
python -m tools.probes.continual.run --assets ROOT --order B --idle-first --out idle-b.jsonl
python -m tools.probes.continual.audit --table idle-b.jsonl
```

## Timing an individual training step

The separate general-purpose [step profiler](../train_step_profile.py) keeps
its assistant defaults and accepts a public asset root, thread limit and
JSONL file of string `source`, `prompt` and `response` fields. It reads only
the requested nonblank prefix. It reports input time, model construction,
per-record preparation, elapsed training time per observed tick, updates,
eventless positions and process peak RSS on Linux and macOS. A wave without
an elapsed tick reports `null` for cost per tick. The cProfile listing
includes instrumentation overhead. Use a separate process and the same
resource limits as for any native run. The assistant here has different
defaults from the small sequential experiment.

```bash
python tools/probes/train_step_profile.py --assets ROOT --curriculum public.jsonl --records 1 --threads 1
```

The audit also counts complete color contrasts. For each object in a given
wording, the two questions differ only in color. Both native answers must
match their respective labels and terminate correctly. A constant answer
can earn 4/16 individual matches on the full panel, yet passes zero pairs.
The JSON output includes response frequencies and the exact pair identities
for each panel and wording. This diagnostic was added after observing a
constant response and does not change the predefined joint screen.
