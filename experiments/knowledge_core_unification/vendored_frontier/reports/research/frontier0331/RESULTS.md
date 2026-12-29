# Frontier 03.3.1 · A useful binding signal with two distinct failure modes

**Decision: research only.** Neither seed passes all preregistered checks.
No install, continual-learning or GPU claim. The study tests a scoped sensory
intervention on the frozen native free route. Input boundaries are supplied.

[Locked protocol](https://github.com/GitMaxer/lane1beta/blob/d109730ec178aea48caaea9f1396e96c85fa18c3/reports/research/frontier0331/README.md)
· [Methods](METHODS.md) · [Measurements](MEASUREMENTS.md)
· [Escaped decision ledger](decisions.csv) · [Native jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52412845415)

## Results

| Seed | A fresh → stock → bound | Stock | Question | Bound | Crossed | Limiting check |
|---|---|---|---|---|---|---|
| 1885 | 0 → 8 → 8 of 8 | 12/24 | 14/24 | **21/24** | 0/24 | Two previously correct stock cases lost |
| 1886 | 0 → 2 → 2 of 8 | 8/24 | 11/24 | **14/24** | 9/24 | Failed to acquire A before intervention |

The 24 trials for each arm use identical text on both owners. Exact means the
specified singleton answer followed by a native EOS without eventless decisions.
The stock seed-1885 owner always says black. Its 12 correct answers include
correct defaults. We retain all of them in the comparison. The bound arm gained
11 and lost 2 vs stock, gained 7 and lost none vs question. Its counts were 7/8
in each of base, property swap and paraphrase. For lantern/basket and John/Jon
it produced 6/6 in each family, for violin/teapot 5/6 and for Mark/Marc 4/6.

### Why the sign matters

On 1885, reversing which clause is bound to the queried entity kept **8/8**
strict paraphrase vs assignment orderings in physical decoder space. It also
produced **24/24 wrong colours**, each with EOS. Correct binding had the same
8/8 orderings and answered 21/24 correctly. Merely making opposite meanings
distinguishable does not specify which direction the existing output columns
will prefer. With only the question trace there were no exact focus collisions
either, yet only 4/12 focus pairs had both answers correct. Bound reached 9/12.
For property swaps, the corresponding pair counts were 0/8 and 6/8.

For example, the input "The lantern is black and the basket is white."
was followed by a question about either the lantern or the basket.
Stock returned black twice. Bound returned black and white respectively.
Swapping the colours in the statement reversed both bound answers. Reordering
the two clauses preserved them. This comparison holds the entity names fixed.

| 1885 contrast | Stock | Question | Bound | Crossed |
|---|---|---|---|---|
| Median decoder-read distance, property change | 0.02662 | 0.02719 | 0.30874 | 0.36008 |
| Median decoder-read distance, reordered wording | 0.02662 | 0.02719 | 0.02761 | 0.02805 |
| Focus pairs with identical physical reads | 12/12 | 0/12 | 0/12 | 0/12 |

The question plus binding intervention changes only the decoder query,
after CA3 selection and preparation. The native capture enforces those upstream
invariants. It neither masks the 50,257 outputs nor emits an answer itself.
The sign flip is a directional control at the same per-term gain. Total
perturbation norms can differ because of the common question component.

### Paired first-token effects

For each question, subtract the control's target margin from the bound
target margin. The margin is the target score minus the strongest competing
score over the full vocabulary. Both arms had a first event in all comparisons
below. The sign counts are a follow-up analysis of the decision ledger.

| Seed | Control | Improved | Unchanged | Worsened | Min change | Median | Max change |
|---|---|---|---|---|---|---|---|
| 1885 | Question | 24 | 0 | 0 | +0.09496 | +0.94744 | +1.65955 |
| 1885 | Crossed | 24 | 0 | 0 | +1.32642 | +1.79156 | +3.04401 |
| 1886 | Question | 16 | 0 | 8 | -0.70722 | +0.18779 | +1.86941 |
| 1886 | Crossed | 24 | 0 | 0 | +0.01877 | +0.68036 | +2.09552 |

Every matched bound margin beat its crossed counterpart on both owners.
The more stringent question-only comparison was mixed on 1886. The panel
reuses four entity pairs, two colours, and related prompts across owners.
These counts give a direction on a controlled panel, without treating
the trials as independent or estimating population accuracy.

### Where the bound arm failed

| Seed 1885 case | Expected | Literal free output, JSON string | Correct rank | Margin |
|---|---|---|---|---|
| new_objects.swap.0 | white | `" black<\u007cendoftext\u007c>"` | 2 | -0.027232 |
| new_names.base.0 | black | `" white<\u007cendoftext\u007c>"` | 2 | -0.017362 |
| new_names.para.0 | black | `" white<\u007cendoftext\u007c>"` | 2 | -0.004801 |

All three had the intended clause address and the correct token ranked second.
The last two probe the same Mark property in both clause orders. The question
control had already lost both, so they are regressions against stock only.
No threshold, logit, gain or gate was changed. The 1885 first-rank margins
of successful bound cases were at least 0.3245 on this small panel.

Seed 1886 is exploratory. Stock had six absent first events, versus zero
in each of the three active arms. The bound gain over question was confined
to the Mark/Marc family (3/6 → 6/6). Both arms scored 6/13 on single-pole
inputs, and 5/11 (question) vs 8/11 (bound) on two-pole inputs. This split
is descriptive, since the prompt mix varies with the number of poles.
The intended token ranked second in six bound errors and third in four.
All ten errors are shown in the case table and ledger. Correct
address selection (24/24 for each seed) was insufficient for correct generation.

### Separate memory diagnostic

On 1885 with bound, the constructed three-role memory had 96/96 base self-reads
and 96/96 reordering reads at the decoder-query layer. Exchanging properties
while retaining the identities left 0/96 accepted correct reads. All 96 were
ambiguous. At the physical decoder read the same three values were 16, 16 and
4 of 96, respectively. On 1886 the physical decoder-read diagnostic abstained
on all 96 in each view for bound. An abstention is a result of the fixed
similarity floor and gap rule. It is not proof of complete loss of information.
The observations are contextual question states, and the constructed worlds
reuse observations. They are neither independent language tests nor stored
native episodes. The result motivates keeping identity separate from attributes.

The angular replay independently recovered all base and reordering aggregate
bins across both jobs (7,680 derived lookups). The remaining 3,840 swap
lookups have denominator checks only. The tensor profile is an offline
factorization. Exact zero, nonzero below display precision and unavailable
are distinguished by the count columns in the measurements.

## Evidence and reproducibility

Two isolated CPU jobs on fresh 4×256 Flat owners. Each ran 36 lexical
presentations, 360 training ticks and 72 dendritic updates. Mesh updates were
69 and 68. Per owner there were 96 main free decisions at the prompt level,
24 A controls, eight repeats and 144 pair records. All 16 repeats and the
owner digest checks passed. The two A panels after training exercised an
inactive adapter path by design. They cannot establish lifelong retention.

| Seed | Native seconds | Peak monitored RSS | Evidence |
|---|---|---|---|
| 1885 | 706.97 | 798.1 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52412845415/artifacts/18099998114) |
| 1886 | 583.80 | 811.2 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52412845415/artifacts/18098408451) |

Both reports point to d109730ec178aea48caaea9f1396e96c85fa18c3 and
runtime SHA-256 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71.
The source check pinned the native tree to 7a30b5f6a17fd754ae465d53cf2972f32e7eccf7.
The later audit commit 1c23f83a77087e3a440cfb9d7dbd22a30f9c8e45 did not
change any of the five experimental files. Source fields are emitted at start.
Read case.decisions, case.rank, case.output, case.route, pair.layers,
pair.opposing_margin_bound, parity.counts and end.restored for the key checks.

A post-hoc comparison with [03.2](https://github.com/GitMaxer/lane1beta/actions/runs/52405264990)
on overlapping stock prompts and eligible two-pole question prompts found
matching decisions, ticks, first-event status and target ranks on 30/30
comparisons. Independent-run feature hashes differed. The maximum absolute
first-margin change for observed cases was below 0.000003. Bitwise repeat
claims apply only within the paired owner.

## Next discriminating test

Hold the address fixed across changes in properties. Independently vary the
attribute payload and the shared entity code. Compare the existing question
control against a key-preserving binding using unseen entities, reversed
assignments, a third property and withheld clause forms. Keep 1886 as a
negative acquisition control and qualify additional owners independently
of the event panel. A broader test must learn or infer the boundaries.
