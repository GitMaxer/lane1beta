# Reading and reproducing the position experiment

[Primary protocol at launch](https://github.com/GitMaxer/lane1beta/blob/10984f1829f20bc80dd75fff21c230dcee1a92d9/reports/research/frontier0336/README.md)
· [Primary jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52603871462)
· [Replication protocol](https://github.com/GitMaxer/lane1beta/blob/1957dd08bde43a05c6e36598f252fa3012bbcd71/reports/research/frontier0336/TRANSFER.md)
· [Corrected replication jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52607607793)

## How to reproduce the numbers

The two CSV files per instance preserve all machine-readable study
records, including receipts for individual targets and free utterances.
Use Python 3.11 or compatible with NumPy from the original PR checkout.
Reconstruction requires no models, GPU, Torch, private data or network.

    folder=reports/research/frontier0336
    python -m unittest discover -s tests -p 'test_frontier_continuation*.py'
    python -m tools.probes.frontier_continuation_tables --receipts "$folder/receipts" --out rebuilt
    python -m tools.probes.frontier_continuation_chart rebuilt
    diff -ru "$folder/receipts" rebuilt/receipts
    for name in MEASUREMENTS.md audit.json continuation.svg; do cmp "$folder/$name" "rebuilt/$name"; done

Alternatively extract the original workflow artifacts into directories
named for each artifact. Use only the 15 successful primary jobs and six
corrected jobs. No mixing across commits within a panel.

    python -m tools.probes.frontier_continuation_tables --logs continuation-*-evidence/geometry.log replication-*-evidence/geometry.log --out rebuilt
    python -m tools.probes.frontier_continuation_chart rebuilt

[Run index](runs.csv) gives workflow and job IDs, source, completion,
process duration and sampled peak RSS per job. Each [primary](https://github.com/GitMaxer/lane1beta/blob/10984f1829f20bc80dd75fff21c230dcee1a92d9/.github/workflows/frontier0336-continuation.yml)
or [replication](https://github.com/GitMaxer/lane1beta/blob/9ac92f5206073f40ee5a6d5f6bd6e2b60dfbc25b/.github/workflows/frontier0336-transfer.yml)
job has its own Linux CPU instance. The native process uses one Torch
thread with monitored ceilings of 3.5 GiB and 3,900 seconds. Runtime,
historical observers and public BPE assets are checked against pins.
The two studies used the same production tree. The research hooks are
scoped inside each process. No checkpoint is loaded or exported.

## Exclusions

All six [initial replication jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52604683099)
failed the post-stock owner check. Preserve [all 564 recorded outputs](excluded.csv)
separately. No job in this series entered either decision. The [correction](TRANSFER.md)
restricts the observer's discarded diagnostic reference to an already
registered word. Flat includes the worker BPE cache in its snapshot. The
original dummy lookup ran before the individual evaluation transaction.
The correction removed this exposure. The mismatch itself does not
prove the changed field. The corrected jobs keep all block, utterance
and memory-construction checks. Each uses fresh training.
A matching seed fixes the intended schedule and initialization procedure,
without guaranteeing identical trajectories across CPU workers. Differences
between independently trained systems include all downstream changes in
plasticity, activity and recovery. Stronger within-instance comparisons
use the same restored owner, prompt and observed first decision.

## Receipt schema

[Tables and individual links](MEASUREMENTS.md) and [grouped counters](audit.json)
come from the [auditor](../../../tools/probes/frontier_continuation_audit.py).
It rejects incomplete matrices, wrong panels, duplicate logs, missing
training calls, changed paired prefixes, inconsistent activity or rank
records, damaged repeats and restoration failures. An offline audit
tests internal consistency and cannot authenticate arbitrary replacement logs.

- Parse CSV first. The record number restores interleaving across both
  files. Stage, block, key, task, prompt, output, finish, arm, receipt
  and upstream are plain text. Output preserves leading whitespace.
  The derived columns phase and outcome are also plain text. Other
  populated values are JSON. An empty field outside output means absent.
  A literal null indicates an unavailable value.
- Learning contains start, labels, trained, snapshot, train, credit,
  repeat and end. At every wave join index 0–44 to the ordered responses
  from the [Echo schedule](../../../tools/probes/frontier_episode_panel.py),
  including EOS. Pos is zero-based. First, stop, continue and terminal
  distinguish the first word, EOS at position one, a second word at
  position one, and EOS at position two. The observed readout must be
  eventful for a measured pre-update rank. Gain is the native scalar
  before the local factor. Delta is the measured norm of the rounded
  weight change. Credit ticks count physical Mesh credit reported by
  the learner. A skipped teacher call has no fabricated gradient.
- Speech contains one row per free response. IDs are actual committed
  decisions. Expected is a derived scoring field, null for fallback.
  Steps give the original plan query hash, actual feature hash, frame
  ticks, recovery, winner and EOS margin. Path records the delivered
  phase query hash, cosine of the analog mixture with that query before
  and after rotation, cosine after the temporal codec, physical activity
  and the target's rank and margins. Scores are computed on detached
  copies after free generation. For the continuation endpoint use only
  valid second events after the correct first ID. Rank is one plus the
  number of strictly greater scores. The target minus EOS margin differs
  from the margin against the strongest *other* ID.
- A missing event commits no ID. A three-ID prefix with no EOS is a
  budget failure. Quiet, roll and hold are scored against the original
  instruction. Every changed input preserves norm. Only the assisted
  plan can receive a new phase. Stock and inactive requests bypass
  phase substitution and focus. Lexical rechecks compare the full
  observed response before and after the evaluation panel on a single
  restored instance. This does not measure retention through new learning.

## Limits of the intervention

The speaker uses the native public vocabulary and physical Mesh read.
The supplied Echo schedule provides supervision. At test time an external
bank holds six confirmed associations and supplied prototypes schedule
their use. The second word in a double request is a copy of the cue in
the question. The first is a retrieved external fact. The third neutral
direction supplies an explicit timing prior. None of these tests establish
acquisition of the six facts by native synapses, unconstrained sentence
length or learned grammar. The separate replication changes all nine
lexical identities and retrains the speakers. It retains the same grammar,
role graph and number of words.
