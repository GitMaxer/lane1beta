# Frontier 03.3.3 · The address was correct. What did Ziwago say?

**Hold the bounded adapter. The primary gate and the separate strict
replication both failed.** A stronger intervention exposed a useful
direction in the late query. Its signed preference survived all 64
new binary prompts. On 21 of them the native speaker stopped before
saying the word. No change to production, existing weights or master.

[Fixed design](https://github.com/GitMaxer/lane1beta/blob/7d69d39470c02720344fa98f467385477c791514/reports/research/frontier0333/README.md)
· [Methods](METHODS.md) · [Per-seed measurements](MEASUREMENTS.md)
· [Ablation](ECHO.md) · [New cohorts](TRANSFER.md)
· [Implementation](../../../tools/probes/frontier_bidirectional.py)

## Three experiments, three different claims

| Experiment | Readout | Exact with EOS | Both directions correct | What was tested |
|---|---|---|---|---|
| Primary, four taught words | Bounded dual | 17/64 | 0/32 | Retrieve color from a name and a name from a color |
| Primary, same owners after expansion | Bounded dual | 42/256 | 0/128 | Retain clothing and add three more families |
| Exploratory rerun of four-word clothing | Axis only | 64/64 | 32/32 | Isolate the signed role contrast at readout |
| Fresh four-word cohorts | Axis only | 43/64 | 16/32 | Vary wording, seed and role family |

These are separate experiments. None was pooled to change the decision.
Each pair requires exact free answers to two independent questions about
one fact. A relation appears in both clause orders. Counts share prompts,
owners and lexical histories. Each reported response uses the full ordered
50,257-token vocabulary and requires the intended word followed by EOS.

The experimental adapter aligns two parallel clauses, records two local
role links per fact and finds a unique row and role from question words.
A 2×2 table of whole clauses, including two hypothetical exchanges, gives
the main effect of the **opposite** role. In the primary arm this perturbs
the decoder query by a bounded amount. The probe supplies the scaffold and
the roles are binary. The algorithm has access to the words of both
possible answers inside the prompt. No expected ID, mask or output scores
are supplied to the intervention. Ziwago supplies the actual token vectors,
upstream states, physical readout and free speech. This design does not
test autonomous discovery of a grammar or persistence without the scene.

## Primary decision

The four training runs passed restoration and resource checks. Zero of
four owners passed both lexical phases, below the required two. Even
before expansion, the three fully qualified small-phase owners scored
13/48 with dual and **0/24** reciprocal. No arm completed a single
four-question scene in either phase. The earlier
[03.3.2 result](../frontier0332/RESULTS.md) used two spoken colors.
Adding names as competing spoken outputs and changing the curriculum
precludes a direct regression comparison with its 72/72.

| Phase | Arm | Forward | Reverse | Exact | Reciprocal | Both assignments | First events | Both outputs lexically ready, exact |
|---|---|---|---|---|---|---|---|---|
| Small | Stock | 7/32 | 1/32 | 8/64 | 0/32 | 2/32 | 62/64 | 8/56 |
| Small | Question | 5/32 | 1/32 | 6/64 | 0/32 | 0/32 | 64/64 | 6/56 |
| Small | Dual | 15/32 | 2/32 | 17/64 | 0/32 | 5/32 | 64/64 | 17/56 |
| Small | Flipped | 3/32 | 0/32 | 3/64 | 0/32 | 0/32 | 64/64 | 3/56 |
| Expanded | Stock | 11/128 | 24/128 | 35/256 | 0/128 | 2/128 | 256/256 | 27/120 |
| Expanded | Question | 11/128 | 20/128 | 31/256 | 0/128 | 2/128 | 256/256 | 23/120 |
| Expanded | Dual | 15/128 | 27/128 | 42/256 | 0/128 | 6/128 | 256/256 | 34/120 |
| Expanded | Flipped | 9/128 | 16/128 | 25/256 | 0/128 | 2/128 | 256/256 | 18/120 |

- Against stock, dual gained nine and lost zero answers in the small
  phase. It gained nine and lost two after expansion. Both losses were on
  1886, act.0.0.right.0 and carry.1.1.right.1. Against question-only it
  gained eleven with no losses in each phase.
- Two absent first events occurred under small-phase stock on 1888.
  Every other primary relational decision had support. An immediate EOS
  is an event. Dual emitted it once in the small phase and 54 times after
  expansion. None of the dual errors involved saying the correct word
  and then failing to terminate.
- Expanded dual forward and reverse counts were 7 and 3 for clothing,
  8 and 0 for appearance, 0 and 10 for action, 0 and 14 for possession.
  Each denominator is 32. The 8 appearance hits were all white.

### Did the addressed signal reach speech?

The address matched both row and source role on **320/320** dual trials.
Against the same direction with negative sign, the physical target-minus-
alternative gap increased on 64/64 small and 230/256 expanded trials.
Against the question cue alone it increased on 64/64 and 229/256.
This directional sensitivity coexists with weak absolute preferences.

| Dual diagnostic | Small | Expanded |
|---|---|---|
| Target beat the other candidate | 38/64 | 138/256 |
| Exact among these positive gaps | 17/38 | 42/138 |
| First emitted word copied the cue in a positive-gap error | 18/21 | 39/96 |
| All first-token cue copies | 39/64 | 83/256 |
| Wrong alternative / outside both candidate words | 2 / 45 | 24 / 190 |
| Changed decision sequence after clause reordering | 12/32 | 43/128 |

Proximity degraded between the small-phase decoder query and physical
readout. The held-out lexical state of the intended word was closer than
its competitor on 46/64 queries. At the physical read, 30/56 available
comparisons favored the intended word and eight comparisons were missing.
Reordering moved the physical read less than changing the assignment
on only 7/16 small and 31/64 expanded anchors. These descriptive distances
do not establish an order-invariant representation or localize a single
causal failure to a particular layer.

### Vocabulary expansion and retention

| Seed and all free outputs | Small lexical /8 | Expanded lexical /18 | Small dual /16 | Repeated clothing /16 | Gained / lost on clothing |
|---|---|---|---|---|---|
| [1885](decisions-1885.csv) | 8 | 8 | 4 | 4 | 1 / 1 |
| [1886](decisions-1886.csv) | 8 | 6 | 4 | 0 | 0 / 4 |
| [1887](decisions-1887.csv) | 8 | 8 | 5 | 5 | 1 / 1 |
| [1888](decisions-1888.csv) | 4 | 8 | 4 | 1 | 0 / 3 |

The original four words passed 28/32 lexical probes before and 30/32
after expansion. On 1888 the four small misses were absent first events
for John and Mark. On 1886 black later produced immediate EOS twice.
The five new words passed **0/40** probes. Across the four arms, 448 of
1,024 expanded relational questions required one of the new words.
**None of the 1,024 outputs contained any of them.** Observed sequences
were John plus EOS (393), white plus EOS (214), immediate EOS (207),
Mark plus EOS (153) and black plus EOS (57). For dual, 0/112 new-word
targets were exact. Repeated clothing answers fell from 17 to 10, with
nine losses and two gains despite rehearsal.

New words had 12 presentations each. The four original words had 30 each
by the end. Training recorded 553 Mesh and 576 dendritic token updates in
the first phase, then 703 and 864. These data confound learning order,
exposure and vocabulary size. They do not establish a four-word capacity
limit. A useful next comparison is equal exposure from the start versus
staged introduction with matched cumulative counts.

### Ambiguous and unsupported input

All 24 negative controls withheld selection and reproduced the designated
fallback. Twelve were unsupported, four had no matching cue and eight had
multiple matches. All 24 had first events. Seventeen still said a word,
including nine John, six white and two black. Seven emitted immediate EOS.
For example, the unsupported “Today was quiet. What happened?” on 1888
elicited ` John<|endoftext|>`. Withholding a link does not teach abstention.

## What changed when the whole query was replaced?

After observing cue repetition on 1887, the [exploratory rerun](ECHO.md)
removed only the question term, then separately replaced the entire late
query with the normalized opposite-role contrast. Muting the term moved
16/64 to 17/64 with no reciprocal pairs. The axis gave 64/64 and its
negative emitted the opposite word in 64/64. This is a much stronger
intervention. The base is removed, the direction is amplified and the
query norm is preserved. Cross-run output IDs on dual agreed in 61/64.
The full state digests differed on every retrained owner.

The [new cohorts](TRANSFER.md) show a narrower result. Axis achieved
12/16 on clothing, 4/16 on appearance, 16/16 on actions and 11/16 on
possession. The last owner failed lexical qualification. On all 64 the
correct word beat its alternative. In **all 21 errors**, EOS won outright
and the target ranked second. These are failures of free generation.
No alternative was substituted. Only one of the three qualified owners
achieved all eight reciprocal pairs.

The next experiment should separate the directional evidence for a word
from the decision to begin or end speech. Preserve the native EOS competitor.
Test a graded transition from the native query toward the read direction,
with matched-angle wrong-sign and unrelated-direction controls. Include
cases requiring immediate silence, normal one-word termination and
multiword responses. Keep lexical acquisition, within-owner rollback and
seed reproducibility as independent checks. No gain on these binary prompts
alone would justify installation.

## Evidence and scope

Each job ran one fresh native Flat 4×256 coincidence instance on one CPU
thread, with a 3.5 GiB and 3,900 s monitor. All twelve exited successfully.
There were eight distinct seeds. No GPU or user checkpoint was involved.

| Workflow and source | Native jobs | Guard peak RSS range, MiB | Guard elapsed range, seconds |
|---|---|---|---|
| [Primary](https://github.com/GitMaxer/lane1beta/actions/runs/52489944821) · 7d69d394 | 4/4 | 818.3–833.2 | 1811.52–3054.72 |
| [Ablation](https://github.com/GitMaxer/lane1beta/actions/runs/52495507224) · ad99b6a9 | 4/4 | 802.3–833.3 | 465.61–613.69 |
| [New cohorts](https://github.com/GitMaxer/lane1beta/actions/runs/52497281455) · d2666705 | 4/4 | 798.9–812.2 | 414.79–523.95 |

All sources reported runtime SHA-256
`87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.
The guard data come from job log FRONTIER0333_GUARD. The raw artifacts
contain geometry.log with 493 primary or 94 follow-up records per run.
See start.source, train, case.route, case.decisions, case.rank, case.gap,
geometry, lexical, negative.base, block and end where applicable. The
[decision ledgers](MEASUREMENTS.md), [echo.csv](echo.csv) and
[transfer.csv](transfer.csv) include 2,176 observations across all arms,
including lexical rechecks and both negative responses. The 128 exact
verification repeats are excluded. [Prompts](prompts.csv), [replication
prompts](transfer-prompts.csv) and [audit instructions](METHODS.md) give
keys and reproduction steps. No latent vectors or model snapshots are
exported.
