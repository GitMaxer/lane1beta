# Frontier 03.3.2 · Correct color retrieval and fragile identity at readout

**Decision. Advance the controlled research program. Keep production unchanged.**
Two of the four fresh owners passed the lexical prerequisite, including a
previously untested seed. Both cleared every predeclared behavioral check.
Their 72 paired primary responses were all correct. The physical response
code was much more sensitive to the requested color than to the carrier.
An identity-preserving long-term memory has yet to be demonstrated.

[Protocol before measurement](https://github.com/GitMaxer/lane1beta/blob/75446e485f037439be80b721b306da327bf6a045/reports/research/frontier0332/README.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175)
· [Methods](METHODS.md) · [All measured panels](MEASUREMENTS.md)
· [Order comparisons](reorders.csv)

## Paired free answers

Each cell after the A check is exact singleton plus EOS on 36 prompts.
Stock uses native aggregation. Query adds only the question trace. Bound
repeats 03.3.1. Factor separates the identity key and the whole-clause value.
Reversed negates the factor event term at the same projected length.

| Seed | A /8 | Stock | Query | Bound | Factor | Reversed | Decision |
|---|---|---|---|---|---|---|---|
| [1885](decisions-1885.csv) | 8 | 18 | 21 | 31 | **36** | 0 | Pass |
| [1886](decisions-1886.csv) | 2 | 14 | 17 | 23 | **26** | 7 | Exploratory |
| [1887](decisions-1887.csv) | 8 | 18 | 18 | 32 | **36** | 0 | Pass, new seed |
| [1888](decisions-1888.csv) | 6 | 19 | 19 | 35 | **35** | 3 | Exploratory, tied bound |

- Qualified owners. Factor reached 48/48 on the original panel and 24/24
  on the new entities and frames. Bound reached 42/48 and 21/24. Across both
  panels the gain was 9/72, or 12.5 percentage points, with zero losses.
  Reversed gave the opposite color with EOS in all 72 cases. Stock had 36/72
  and query 39/72.
- All four owners, descriptively. Factor reached 133/144 vs 121/144 for
  bound. Gains by seed were 5, 3, 4 and 0, with no lost exact answers vs
  bound, query or stock. Both nonqualifying owners are included. A controls
  under the inactive adapter matched post-training decisions, including the
  failed ones. This does not measure long-term retention.
- Missing first events. On seed 1886 stock lacked 6/36 primary and 9/12
  stress events. On 1888 it lacked 1/12 stress events. Every other arm
  had a first event in 48/48 prompts on every owner. No missing response
  was counted as a hit. Unobserved rank and margin remain empty.

These are a small number of repeated controlled structures, two trained
answer tokens and four initializations. The two qualifying seeds saw the
same questions. The counts do not estimate open-domain accuracy. Results
depend on supplied parallel clause boundaries and local key matching.

## Which failures changed

Paired first-token target margin is the target score minus the strongest
competitor over 50,257 outputs. These are all nine improvements vs bound
on qualified seeds. Margins are rounded. Exact escaped strings, including
leading whitespace and EOS, are in the ledgers.

| Seed | Case | Bound → factor | Margin before | Margin after |
|---|---|---|---|---|
| 1885 | new_objects.swap.0 | black → white | −0.02723 | +0.32946 |
| 1885 | new_names.base.0 | white → black | −0.01737 | +0.37743 |
| 1885 | new_names.para.0 | white → black | −0.00480 | +0.38356 |
| 1885 | transfer_names.base.0 | black → white | −0.25512 | +0.54844 |
| 1885 | transfer_names.para.0 | black → white | −0.18869 | +0.62408 |
| 1887 | objects.swap.0 | black → white | −1.43358 | +1.06309 |
| 1887 | names.swap.0 | black → white | −0.07474 | +0.27595 |
| 1887 | new_objects.swap.0 | black → white | −1.43879 | +0.10573 |
| 1887 | transfer_names.base.0 | black → white | −1.51076 | +0.39898 |

The 1885 gains include all three failures previously observed in 03.3.1.
Margins improved vs bound on 34/36 and 36/36 primary prompts on 1885 and
1887. For 1886 and 1888 these counts were 31/36 and 26/36. No gain, threshold
or output column was tuned after seeing answers.

## A third color separates recognition from verbal output

The additional 12 stress questions per seed mix red with black or white.
They remain outside the primary score. Factor selected the intended key in
48/48 stress cases. It gave 23/24 correct familiar-color answers but **0/24
for red**, as did every control on red. All 24 factor red targets had
observable first events, with target ranks from 2,052 to 49,163. The extra
familiar-color miss was red_objects.base.1 on 1887. The output was black,
the target white. The design has no red lexical teaching. It cannot determine
whether adding red to the identical lexical schedule would suffice.

## What was separated

The explicit key followed the entity in 64/64 exchanged-focus comparisons
across the eight families and four owners. The averaged value followed the
property in 64/64. This is a structural control. The whole-clause table
retains a dependence on the pair of carriers. It supplies no stand-alone
color token to the decoder.

Below, each cell is the share of centered variation at the physical decoder
read across the six primary families. Shares describe these measured contrasts.
They cannot be interpreted as percentages of all information stored by Flat.

| Seed | Entity, bound → factor | Property, bound → factor | Interaction, bound → factor |
|---|---|---|---|
| 1885 | 13.0% → 3.7% | 82.8% → 93.6% | 4.2% → 2.7% |
| 1886 | 9.4% → 4.4% | 21.4% → 34.1% | 69.2% → 61.5% |
| 1887 | 26.2% → 7.1% | 45.7% → 75.2% | 28.1% → 17.7% |
| 1888 | 27.2% → 18.0% | 49.3% → 61.1% | 23.5% → 21.0% |

Absolute main-effect energy for the entity also decreased on all four owners.
On 1885 it fell from 0.02200 to 0.00809. On 1887 it fell from 0.04186 to
0.01928. The measured output is specialized for answering a property question.
That could be useful. Loss of identity elsewhere in the organism cannot be
inferred from this experiment.

### A correct parity completion can conceal two wrong bindings

The offline three-role test reuses the four original families in constructed
worlds. On **each** qualifying seed the factor physical read yielded 96/96
aligned lookups after a clause reorder. After exchanging properties it gave
64 ambiguous lookups and 32 completions with both known references inverted.
The old parity-only metric would count those 32 as successes. **Zero of 96**
had both correct identities. The same issue is visible by design on the
explicit value slot, with 96 double inversions, while the key slot stays
aligned 96/96. These lookups are correlated. None are verbal responses.

Lowering the offline gap from 0.05 to 0.025 produced 96 double inversions
on 1885 and 68 on 1887. It recovered zero aligned swap cases on both.
Increasing it to 0.075 left 16 and 4 double inversions respectively and
zero aligned cases. No acceptance rule affected free generation.

### Post-hoc check of clause ordering

Among the 48 primary base/reordering pairs in factor, 38 retained the same
CA3 membership, including 35 with different order. None changed their
answer. Of 10 pairs with different membership, two changed the answer.
Both were on unqualified owners. Jon on 1886 and Mark on 1888 changed
despite identical key and value directions to numerical precision. Bound
had 3/10 changes in that subgroup. Membership was observed, not manipulated,
so this comparison alone does not identify a causal failure in CA3.
See [paired records](reorders.csv) for the actual indices and distances.

## Provenance and checks

Four dedicated hosted CPU jobs. Each used a fresh 4×256 native owner,
36 lexical presentations, 360 training ticks and 72 dendritic updates.
Each job passed 88 preflight tests. All 40 repeats matched within owner.
All four restoration checks passed. The largest factor reconstruction
error was below 9e−17. Maximum event budget mismatch was below 2e−16.
All 192 factor prompts used the addressed path. No master, GPU or installed
adapter was used.

| Seed | Mesh updates | Native seconds | Peak monitored RSS | Evidence |
|---|---|---|---|---|
| 1885 | 69 | 1597.78 | 819.8 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175/artifacts/18104021399) |
| 1886 | 68 | 1077.81 | 830.9 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175/artifacts/18102647538) |
| 1887 | 71 | 1810.82 | 876.0 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175/artifacts/18104425998) |
| 1888 | 69 | 1243.48 | 893.5 MiB | [Artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52419703175/artifacts/18104160315) |

All jobs attest to checkout 75446e485f037439be80b721b306da327bf6a045 and
runtime SHA-256 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71.
The hook checks upstream equality and the delivered query on every paired
case. The audit reads 326 records per seed. The 1,056 logged responses cover
960 free probes and 96 lexical controls. Source fields and replay commands
are in [Methods](METHODS.md).

Across the prior [03.3.1 run](https://github.com/GitMaxer/lane1beta/actions/runs/52412845415)
and this one, all 144 overlapping stock, query and bound decisions on seeds
1885 and 1886 matched on output IDs, ticks, first-event presence and rank.
Eventful feature hashes differed. The maximum absolute margin difference for
query and bound was below 0.00001. In 1885 stock, 12/24 margins shifted
by more than 0.01, up to 1.27985. The reason remains unresolved. All
reported intervention effects are paired within the new run.

## Next discriminating test

Hold the lexical curriculum constant within comparison arms, teach at least
three colors and evaluate both directions of the relation. Ask which entity
has a given property as well as which property belongs to an entity.
Compare a separate identity read with the current property read after
interference, including same-color distractors and new clause forms. Test
CA3 membership separately with an explicit paired intervention. These are
future experiments, outside the 03.3.2 decision.
