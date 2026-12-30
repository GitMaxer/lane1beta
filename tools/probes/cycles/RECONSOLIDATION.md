# Selective reconsolidation over ten nights

This opt-in experiment extends the [three-night protocol](README.md).
It carries a single fresh CPU Flat owner through A B C B C B C B C D.
The first lesson receives no further native training waves. Its training
prompts remain eligible for supervised rehearsal and replay. B and C
receive four lessons each, D is new on the final day. Each family
contributes four training and four heldout questions, with two colors
and the same two short templates as before.

## What changes during learning

On first encounter measure all eight new questions before training. Each
lesson uses three ordinary 120-tick waves. Revisited native episode keys
are deduplicated. New families alone add four labelled shared contexts.
[Waking protection](WAKING.md) checks earlier answers and premature STOP
after every lesson. Keep the
best intact training response across all visits for the forgetting
estimate. Every night measure the entire seen training set before sleep.
After every wake measure both training and heldout sets. Collect additional
pre-sleep heldout panels on nights 3 and 10 only. Every free response is
an unassisted generation over the complete BPE vocabulary. Heldout
questions supply no pair, risk, retirement or model-selection signal.

Sleep opportunities are requested. Observe SWR through NREM tick 1,999,
including late admission. The first 500 ticks use ordinary dynamics.
Then apply the phase regulator. The log's window state records tick 500,
and gate and write receipts cover the shared prefix. At the fork select
ordinary phase regulation or attenuated excitation using measured ATP.
Only if the first continuation exhausts its 4,096-tick budget without
waking may it restart at the identical fork with stronger attenuation,
then inhibition. Record every retry. Never retry based on an answer or
fit score. All controls must share the same final recovery policy, replay
and sleep receipts. A missing confirmed replay dose or uncovered training
item prevents the extra sleep fit and retirement.

## Choosing what to keep

Each key has at most three complete decoder input pairs. At the shared
NREM fork, before observing any control answers, compare protected fits on
disposable projector copies. Use the same verified replay dose, prompt
mass and supervised labels. At each key's latest **complete** observation
compute the smaller of the word and STOP margins against the strongest
other token. The training score uses explicit target prefixes. It is
different from subsequent free recall.

1. Score all available history and a reference fit with just the most
   recent complete pair per key. A key is eligible for revision when
   it has older traces, its full-history margin is below 0.2 and the
   latest-only fit improves that margin. The reserve is a fixed heuristic
   informed by the earlier three-night experiment.
2. Keep full history as the default. Try trimming one oldest pair on
   eligible keys, and, when distinct, refreshing them by dropping both
   older pairs. The latest-only reference is a diagnostic. Ineligible
   keys keep all their available evidence.
3. Reject any revision that turns a positive latest-pair margin into a
   nonpositive one, even for a different key. Minimize the number of
   nonpositive margins, then the number below 0.2, then the number of
   discarded pairs. Exact ties keep history. The guard applies to stored
   training inputs. It cannot certify future free answers.
4. Recompute the chosen update in the live NREM to REM transition.
   Require exact equality with the preview. Commit any retirement only
   after a verified wake and successful fit. Keep the normal per-key
   capacity rule for subsequent observations. This policy never deletes
   an entire key, native episode, or historical risk reference.

On nights 3 and 10 also run history and latest-only from the exact same
fork. Only the adaptive continuation survives. The comparisons isolate
one intervention conditional on earlier updates. A delayed panel follows
600 ordinary awake ticks after night 10, with no further supervised fit.

## Reproduce

Run the physical experiment separately from tests. Use the same public
assets and resource limits as the three-night protocol.

```powershell
python tools/limited_run.py --ram-pct 45 --ram-free-pct 55 --cpu-pct 50 --log ten.log -- python -m tools.probes.cycles.run --assets X:\public --order ABCBCBCBCD --day --seed 1877 --out ten.jsonl
python -m tools.probes.cycles.audit ten.jsonl
```

The standard-library reader also accepts a directory of ordered
`night-*.jsonl.gz` segments. It checks episode age, deduplication,
risk, raw decisions, feature identities, current margins, proposal
support, the revision policy, physical installation and the chain of
carried owners. It cannot recreate neural inputs from hashes.

For each loss after a previous free success, the audit distinguishes
recovery on this wake, correctness at the next pre-sleep panel, and
correctness at all later wakes including the final delay. Reacquisition
after a failed wake cannot count as unbroken retention. Counts are per
question and night, so the same question can have multiple recoveries.
The reader also checks old free training pairs against the pre-sleep
projector by matching both feature hashes. It reports missing pairs
separately from missed predictions.

### Local run recovery

By default the probe saves no weights. To preserve complete nights
locally, add `--save-nights X:\private\new-directory`. Use a new directory
outside Git. Each snapshot contains a full CPU owner, the training traces,
risk history and log prefix. Allow several GB of space. Use only a trusted
local snapshot. To continue, supply `--resume X:\private\run\night-03.snapshot`
with the same checkout, assets, order and seed, and a fresh output path.
Omit the save option or choose another new directory. The reader uses
restricted tensor loading and checks data integrity, configuration and
the restored state against the carry receipt. The digest cannot authenticate
an untrusted file. The resumed log includes the prior prefix and excludes
wall time spent between processes.

### Standalone waking interference check

The fourth day exposed a failure mode of the early-stop correction.
A repeated lesson can pass all four of its own questions while disrupting
the other families. To isolate this case, start a separate process from
the third wake. Use a local snapshot made by the same checkout and
repeat the original `--wake-policy` and `--compare-wake` settings. The
standalone diagnostic requires full acquisition on this particular
lesson. The integrated controller has no such requirement.

```powershell
python tools/limited_run.py --ram-pct 45 --ram-free-pct 55 --cpu-pct 50 --log review.log -- python -m tools.probes.cycles.review --assets X:\public --snapshot X:\private\run\night-03.snapshot --out review.jsonl
```

On the repeated lesson require all four new free observations to be
correct with positive word and STOP margins. Score the preceding wake's
other training pairs before and after the waves with the full projector.
If a positive pair loses either position, try one guarded daytime fit
with the existing memory and the four fresh successes. It receives
neither new teacher captures nor replay credit. Evaluate both the
intervention and an untreated copy of the exact same fork after identical
awake ticks. Roll both back. This is a retrospective one-day test.
The intervention never enters the ten-night trajectory.
