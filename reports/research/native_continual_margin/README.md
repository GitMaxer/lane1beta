# Can Flat learn a second color pair and keep the first one?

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
