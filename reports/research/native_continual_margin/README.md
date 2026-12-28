# Can Flat learn a second color pair and keep the first one?

**Decision.** Leave the live learner unchanged. The guard delayed forgetting
but missed the combined retention and acquisition threshold in both orders.
Time before the first lesson also mattered. On this seed B scored 8/8 when
learned first, 5/8 after zero input and 3/8 after A. The six complete logs
cover 576 distinct executions of free generation, 3,240 training ticks,
720 zero-input ticks and 4,163 evaluation ticks, counting the shared AB
prefix only once. Repeated questions are dependent observations.

One public CPU seed (1877), the stock 4 × 256 native Coincidence SLL, 50,257
ordered GPT-2 BPE competitors and two tiny copying tasks. A is tan/red and B
is blue/pink. Each family has four training questions and four heldout
object/color combinations in the same two templates. Both colors occur for
each object. Correct means exactly the expected native token followed by
learned EOS, with no silent decision. Every panel is rolled back.

See the [protocol and runnable commands](../../../tools/probes/continual/README.md).
The logs contain actual answers, ranks, frame and clock receipts, tokenizer
and source hashes, update records and full runtime digests. No checkpoint,
private corpus, inference filter or target-aware decoder is used.

## Learning first, after zero input, and after the other skill

The schedule, per-family training dose (360 ticks), public assets, seed
and initial owner agree. Training first uses the first three waves of the
ordinary AB or BA run. The two late controls reach tick 360 with zero
external input and no lessons, then use waves 4–6. They both reach the
same **full** post-idle owner. Their clock, awake phase, learning gates
and selected weight hashes are checked by the runner. Physical activity and
adaptation can still occur while the input is zero.

| Skill measured | Training history | Exact /8 | Heldout /4 | Updates /72 | Eventless lessons /72 |
|---|---|---:|---:|---:|---:|
| A | first | 8 | 4 | 69 | 3 |
| A | zero input then A | 7 | 4 | 71 | 1 |
| A | B then A, stock | 8 | 4 | 65 | 7 |
| B | first | 8 | 4 | 68 | 4 |
| B | zero input then B | 5 | 2 | 70 | 2 |
| B | A then B, stock | 3 | 1 | 62 | 10 |

**Why the time control matters.** B already loses three exact answers in
the late control. Previous A lessons cost two further net matches compared
with that control, and change which B answers are correct. Both stock runs
trained second also forget all eight answers of the first skill. A given
the second slot still reaches 8/8. This single seed motivates comparing
order and physical state separately on new seeds. It cannot establish an
additive decomposition, identify the mechanism or show general language
ability.

| Order | Policy | Stage | A /8 | Held A /4 | B /8 | Held B /4 | Immediate EOS /16 | Silent onset /16 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| idle+A | stock | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| idle+A | stock | idle360 | 0 | 0 | 0 | 0 | 0 | 0 |
| idle+A | stock | A120 | 0 | 0 | 0 | 0 | 16 | 0 |
| idle+A | stock | A240 | 0 | 0 | 0 | 0 | 16 | 0 |
| idle+A | stock | A360 | 7 | 4 | 0 | 0 | 0 | 1 |
| idle+B | stock | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| idle+B | stock | idle360 | 0 | 0 | 0 | 0 | 0 | 0 |
| idle+B | stock | B120 | 0 | 0 | 0 | 0 | 16 | 0 |
| idle+B | stock | B240 | 0 | 0 | 0 | 0 | 16 | 0 |
| idle+B | stock | B360 | 0 | 0 | 5 | 2 | 10 | 1 |

At idle+A360 the four training outputs are `tan`, `red`, `""`, `red`.
All four heldout answers are correct. The missing training response has
no onset event. At idle+B360 training gives `blue`, `pink`, `blue`, `""`
and heldout gives `blue`, `""`, `blue`, `""`. The training blank has no
onset event and both heldout blanks are immediate EOS.

These two [standalone runs](https://github.com/GitMaxer/lane1beta/commit/04b75ffa3f33648105c5c137263154eac454cd2e)
each have 360 idle ticks, 360 training ticks, 80 free responses and five
checked panel restores. A used 562 evaluation ticks and 787.2 MiB peak RSS.
B used 457 evaluation ticks and 690.3 MiB peak RSS. The full owner SHA-256
after the zero-input interval was
`ce6b63e221409105325c0122db799cfdcaf4f0435a995da57d87f44754821825`.

```bash
d=reports/research/native_continual_margin
python -m tools.probes.continual.audit --table "$d/idle-a.jsonl.gz" "$d/idle-b.jsonl.gz"
```

## A then B from the same owner

**At B240 the guard retains six old answers and acquires three new ones.
At B360 it retains just one old training answer and both policies score
3/8 new.** Neither policy clears the joint screen. The gains disappear on
heldout A by the last wave. The guard remains experimental.

The two complete logs share one physical A phase. Each B phase starts at
tick 360 with the same full exported owner, including RNG state, vocabulary,
and projector. The protected continuation ran first. Native transactional
restore returned the owner to A360 before stock started. The strict audit
matched the entire shared prefix and both entry receipts. The hash of
the restored state is
`31c048bec664ebafd2a6739463ec2ffa801c554c1a01b03b69c683c985ca9468`.

| Order | Policy | Stage | A /8 | Held A /4 | B /8 | Held B /4 | Immediate EOS /16 | Silent onset /16 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| AB | stock | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| AB | stock | A120 | 0 | 0 | 0 | 0 | 16 | 0 |
| AB | stock | A240 | 0 | 0 | 0 | 0 | 16 | 0 |
| AB | stock | A360 | 8 | 4 | 0 | 0 | 0 | 0 |
| AB | stock | B120 | 2 | 0 | 0 | 0 | 14 | 0 |
| AB | stock | B240 | 0 | 0 | 0 | 0 | 16 | 0 |
| AB | stock | B360 | 0 | 0 | 3 | 1 | 0 | 3 |
| AB | compensated | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| AB | compensated | A120 | 0 | 0 | 0 | 0 | 16 | 0 |
| AB | compensated | A240 | 0 | 0 | 0 | 0 | 16 | 0 |
| AB | compensated | A360 | 8 | 4 | 0 | 0 | 0 | 0 |
| AB | compensated | B120 | 8 | 4 | 0 | 0 | 0 | 0 |
| AB | compensated | B240 | 6 | 2 | 3 | 2 | 0 | 0 |
| AB | compensated | B360 | 1 | 0 | 3 | 1 | 0 | 3 |

| Order | Policy | Wording | A /4 | B /4 | Kept / previously correct | Both colors /4 |
|---|---|---|---:|---:|---:|---:|
| AB | stock | swapped | 0 | 2 | 0/1 | 0 |
| AB | stock | novel | 0 | 1 | 1/1 | 0 |
| AB | compensated | swapped | 0 | 2 | 1/1 | 0 |
| AB | compensated | novel | 0 | 2 | 1/1 | 0 |

**What 4/16 means here.** Compensated answers `pink` on all 16 wording
variants. The four exact hits are precisely the four pink targets. Stock
produces 3/16 exact hits. Neither policy answers both colors for any of the
eight object and wording combinations. The complete-pair statistic is a
post-hoc diagnostic. The original screen and all fixed doses are unchanged.
The retention column in the wording table has a denominator of just one
because only one original heldout item was correct at B360.

B360 changes which blue answer is correct. Compensated gains
`B-train-0-blue` and loses `B-train-1-blue` relative to stock. The only old
answer it keeps is `A-train-0-red`. Both branches are silent at onset on
`A-train-1-red`, `B-train-1-pink` and `B-heldout-1-pink`. The empty strings
in this table denote those silences. The repeated three-word output fails
the learned termination requirement.

| B360 | A train | A heldout | B train | B heldout |
|---|---|---|---|---|
| stock | `pink`, `pink`, `blue`, `""` | `pink`, `pink`, `blue`, `pink` | `pink`, `pink`, `blue`, `""` | `pink`, `pink`, `pink`, `""` |
| compensated | `pink`, `red`, `blue`, `""` | `pink`, `pink`, `pink`, `pink` | `blue`, `pink`, `blue blue pink`, `""` | `pink`, `pink`, `pink`, `""` |

### Cost and interpretation

Both B continuations have 62 native updates and ten eventless training
positions. The guard preserves the fixed floors on 61 of 69 old training
reads with positive reference margins. It skips 24 redundant STOP writes
and finds no feasible step once. Across 37 accepted writes the smallest
slack is 0.00000143. The sum of applied update norms is 26.265 versus
17.476 across 62 stock writes. Every old first-token feature hash changes
at every B checkpoint relative to A360. A margin on a stored read cannot
guarantee the next live answer. This comparison measures a bundle of
interventions at equal ticks. It does not isolate a particular mechanism
or equate parameter movement.

The [paired runner](https://github.com/GitMaxer/lane1beta/commit/04b75ffa3f33648105c5c137263154eac454cd2e)
used one thread. The Linux guard reported a peak RSS of 966.3 MiB. Process
time to the last record was 940 s. The two logs each contain 720 training
ticks and 128 free responses. Counting the shared prefix once gives 1,080
training ticks, 192 free responses and 1,548 evaluation ticks. There are
eight verified panel restores per log, four shared. An earlier process
ended before the last stock transfer panel was complete. Only the complete
rerun is included and used for the table.

```bash
d=reports/research/native_continual_margin
python -m tools.probes.continual.audit --paired --table "$d/ab-stock.jsonl.gz" "$d/ab-compensated.jsonl.gz"
```

## B then A, independent preliminary runs

B reaches **8/8** in both runs. At 240 ticks of A, compensation gives 5/8
old and 5/8 new. At 360 it loses **all eight old answers**, and learns two
fewer new answers than stock. None of the three checkpoints passes the
predefined joint screen. Selecting the best heldout checkpoint after the
fact would bias the comparison.

| Order | Policy | Stage | A /8 | Held A /4 | B /8 | Held B /4 | Immediate EOS /16 | Silent onset /16 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BA | stock | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| BA | stock | B120 | 0 | 0 | 0 | 0 | 16 | 0 |
| BA | stock | B240 | 0 | 0 | 0 | 0 | 16 | 0 |
| BA | stock | B360 | 0 | 0 | 8 | 4 | 0 | 0 |
| BA | stock | A120 | 0 | 0 | 2 | 0 | 14 | 0 |
| BA | stock | A240 | 0 | 0 | 0 | 0 | 16 | 0 |
| BA | stock | A360 | 8 | 4 | 0 | 0 | 4 | 0 |
| BA | compensated | initial | 0 | 0 | 0 | 0 | 0 | 0 |
| BA | compensated | B120 | 0 | 0 | 0 | 0 | 16 | 0 |
| BA | compensated | B240 | 0 | 0 | 0 | 0 | 16 | 0 |
| BA | compensated | B360 | 0 | 0 | 8 | 4 | 0 | 0 |
| BA | compensated | A120 | 0 | 0 | 5 | 2 | 11 | 0 |
| BA | compensated | A240 | 5 | 4 | 5 | 2 | 1 | 0 |
| BA | compensated | A360 | 6 | 3 | 0 | 0 | 2 | 0 |

Each run had 720 training ticks, 112 native rollouts and seven verified
restores. Evaluation took 746 ticks for stock and 850 for compensated. Peak
process RSS was 763.8 and 857.4 MiB respectively. All runs used PyTorch
2.14.1+cpu, one thread and the same runtime source hash.

**Matching limitation.** These processes started separately. Their initial
owner, all 64 free rows through B360, four projector hashes, schedules and
72 common training receipts (target, updated, delta, frames) agree. Their
full exported runtime hashes differ at B120, B240 and B360. The runtime
stores wall-clock metadata such as `observed_at`. Only hashes are available
so the exact source of the difference is unknown. The strict `--paired`
comparison rejects this pair. Treat these results as descriptive.

The pilot stock log was recorded at checkout `a352312` with new probe files
outside the index. Both file digests match [the published pilot](https://github.com/GitMaxer/lane1beta/commit/e849b4014a85664f0c928619d386188bd98383a3).
The protected run used [0cd07f3](https://github.com/GitMaxer/lane1beta/commit/0cd07f38f7aa163284f535fe4acc4d140e34f4a1).
The stock pilot has fewer training diagnostics. Both logs preserve the
common fields and include the actual checkout and probe hashes.

### Why the margin check is insufficient

The guard protected 60 positively classified training reads out of 68.
All 42 accepted projector writes met the fixed half-margin floor. The
smallest logged slack was 0.000221. The final eight first-token feature
hashes on B all differed from their B360 values. All eight final margins
for B were negative. Hash changes establish inequality only. This experiment
cannot separate representation drift, a train/generation mismatch, and
changed effective step size. The sum of applied projector update norms on A
was **28.146** for compensated versus **18.023** for stock (42 versus 65
writes). The protected rule also skipped 23 already-correct STOP writes.

At A240 with compensation, the first training question in A produced `tan tan tan`. Its first
word is correct and its termination fails. At A360 the old B answers in
panel order are shown below. An empty string here is immediate EOS. Zero
silent onsets were observed in either run.

| Run | Four training answers | Four heldout answers |
|---|---|---|
| stock | `""`, `red`, `""`, `red` | `""`, `tan`, `""`, `tan` |
| compensated | `""`, `tan`, `""`, `tan` | `tan`, `tan`, `tan`, `tan` |

### Inspect without model dependencies

```bash
d=reports/research/native_continual_margin
python -m tools.probes.continual.audit --table "$d/ba-stock.jsonl.gz" "$d/ba-compensated.jsonl.gz"
python -m tools.probes.continual.audit "$d/ba-compensated.jsonl.gz"
```

Check `free.row.observed_output`, `decision_ids`, `full_rank` and
`finish_reason` in the compressed JSONL. The `train.credits` rows separate
native updates, projector changes and skips. The audit recomputes labels
and outcomes from the logged decisions, including the raw STOP winner.
There is no automatic admission to live training.

## Profiler input cost

A separate Python 3.12.16 microbenchmark requested the first record from
synthetic JSONL using the [step profiler](../../../tools/probes/train_step_profile.py).
The former code read and decoded every line before slicing. The new reader
uses a bounded iterator. The selected records were equal. The table shows
peak Python allocations from one additional `tracemalloc` pass and median
time across nine warm reads. Timing can vary with CPU load. File creation,
imports, training and model memory are outside these numbers.

| Rows | File bytes | Previous peak bytes | Bounded peak bytes | Previous median ms | Bounded median ms |
|---:|---:|---:|---:|---:|---:|
| 2,500 | 263,890 | 1,668,025 | 21,898 | 7.161 | 0.016 |
| 25,000 | 2,663,890 | 16,877,581 | 21,858 | 89.511 | 0.015 |

To recreate the larger memory check at repository root, run the snippet
with Python. Each run uses a temporary public input and leaves no corpus file.

```python
import json
import tempfile
import tracemalloc
from pathlib import Path
from tools.probes.train_step_profile import load_records

def eager(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()][:1]

with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "input.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for i in range(25000):
            prompt = f"The hat is painted tan. Report its color. Item {i}."
            print(json.dumps(dict(source="public", prompt=prompt, response="tan")), file=out)
    assert eager(path) == load_records(path, 1)
    for reader in (eager, lambda p: load_records(p, 1)):
        tracemalloc.start()
        selected = reader(path)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(peak)
```

### First wave versus a repeated lesson

An independent [profile of the 16 × 1024 assistant](profile.txt) used
[the profiler at e607430](https://github.com/GitMaxer/lane1beta/commit/e6074309a7cc35a06df91fc0bca72ca812adddc1),
the public BPE assets, one CPU thread and the assistant's default speech
representation. One row took 42.37 s with 33.88 s cumulative in
`SpikingLanguageLoop.ensure_tokens`. A fresh two-row run took 43.21 s for
the first occurrence and 8.92 s for the second. Both advanced ten physical
ticks, with two spiking updates and zero eventless positions each. Peak RSS
was 2,671.8 MiB for the two-row run. Model construction was separate.

The two-row profile aggregates 34.96 s over both calls to `ensure_tokens`.
It does not attribute that aggregate individually. The first call registers
the vocabulary. The second sees the already-registered IDs. This is a
cold/warm observation under instrumentation. The decoder was unchanged. Investigate vocabulary initialization
separately before extrapolating the first lesson to a corpus.

To reproduce, use the commands in the protocol's timing section with
`--top 8` and one copy of this JSONL row, then a fresh process with
`--records 2 --top 16` and two copies. The text log omits the absolute
checkout and dependency directories.

```json
{"source":"public","prompt":"The hat is painted tan. Report its color.","response":"tan"}
```
