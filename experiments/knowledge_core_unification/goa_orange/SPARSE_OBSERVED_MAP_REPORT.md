# CSA21 — structured observed-input sparse downstream chart

## Method

The dense two-hop map required nearly all intermediate coordinates to
determine exact output (CSA18–19). Instead train the downstream map on
explicit FIT-selected coordinate blocks. For each whole independent
FIT actor omission, recompute source/target standardization without that
actor, then score rank/regularization candidates on the omitted actor.
Bounded exhaustive 1/2/3 paired block subsets of observed 12D invariant
descriptors; rank2/4 configurations. FIT-only lambda/rank/subset choices,
no CAL or HELD selection. Fixed prefix, variance, correlation and fixed
random block controls, dense same-rank/strong equal-memory dense rank
chosen by FIT CV, direct full ridge and mean. Fold CV is a selection
criterion, not unbiased generalization estimate.

SparseObservedMap requires the **exact selected coordinate list and
values**. No source complement filling, zero rows outside learned source
support. Output projected target coordinates/basis/origin, normalized
target frame, explicit unknown orthogonal target rank; full-vector
approximation appears only as labelled diagnostic benchmark RMS. No
execution or fact authority. Numeric memory includes factors/origin,
source/target scales, sparse coordinate uint16 list. Dense canonical
full-input order does not need redundant coordinate metadata (stronger
equal-budget control). No source receipts or Python object memory claim.

## Actual WISDM transfer

12 FIT actor/device families,10,800 arm/context rows. Same independent
FIT2/CAL2/HELD actors as CSA18, known12 vs held6 activity contexts.
Actual intermediate *observed source* is separate from target audit;
all rank/packet/source predictions committed before opening held target
shard. Source windows paired by actor/activity, not synchronous or causal.
300/300 exact observed-source input span checks on selected FIT maps:
60 require2 coordinates,120 require4,120 require6; all produce exact
requested numeric overlap rank2/4, no missing source fill.

Strict projected CAL max RMS≤1.5, measured target variation
coverage≥.20 and ≥.05 gain over FIT mean; independent ≥3 CAL actors
per context. Mean baseline exempt from gain-over-self. Strong
same-basis projected mean additionally tests predictive gain without
changing target rank. Representative correct/served:

|scope|sparse best|fixed prefix|dense same rank (higher bytes)|dense FIT budget|same-basis mean|
|---|---:|---:|---:|---:|---:|
|phone→watch b1 rank2 known|290/345|377/422|243/283|full mean886/896|166/203|
|phone→watch b2 rank4 known|361/393|407/439|410/453|241/284|358/394|
|phone→watch b2 rank4 held|186/206|241/269|212/238|133/159|193/222|
|watch→phone b2 rank2 known|442/473|411/440|380/409|full mean885/897|77/96|
|watch→phone b2 rank4 known|535/566|467/487|510/536|364/395|439/475|
|watch→phone b2 rank4 held|205/222|144/158|203/221|99/111|157/175|
|watch→phone b3 rank4 held|195/220|177/190|203/221|99/111|171/190|

The full mean has different represented width and often broad CAL
coverage; same-basis mean is the rigorous rank-matched no-source
control. Sparse rank2 often improves over same-basis mean; rank4
phone sometimes ties/loses coverage. Dense full higher-memory
diagnostic RMS often strongest; watch→phone b2 rank4 known .671
sparse vs .658 dense same-rank and .660 direct full, held .861 vs
.833/.836. Sparse full diagnostic target approximation is not known
target complement.

Equal-budget dense also permits static max rank2 (864B) under
sparse rank4 b2 (872B), explicit same model in rank2 dense rows:
phone known243/283 and held158/190, watch known380/409 and held118/142.
The FIT-selected dense-budget comparator sometimes chooses rank1.
Sparse rank4 can retain more output rank under equal bytes by
observing fewer input coordinates, but predictive gain not universal.
Many exhaustive selectors lose to simple prefix/correlation on strict
CAL coverage. The pattern is evidence for better FIT stability
selection, **not** a default promotion of exhaustive sparse fitting.

Numeric sizes: b1/r2 548B, b2/r2 616B, b3/r2 684B vs dense same-rank
864B; b2/r4 872B, b3/r4 972B vs dense same-rank1248B. Full dense1632B.
Mean raw target96B without a source read, projected mean480/672B
including learned basis. Input coordinate count2/4/6 vs12; not HKB
query count. Median whole FIT family selection1.113s (all candidate
subsets/ranks/lambdas, no holding out CAL for selection), not serving
latency. Full artifact preserves per-family scores, selections and
predicted-source commitments.

## Actual typed HKB full/partial packet comparison

Six controlled chart fixtures, true sparse dependency blocks(1,4).
Selected exact blocks6/6, five independent CAL qualified, one refused.
30 HELD source projections from pre-existing individual facet packets,
pre-existing multi-facet packet, and full direct packet have equal
numeric overlap (≤1e-12 disagreement), explicit unknown target4.
Target-held projected error29/30 within .35 tolerance; source
projection exactness not target truth. Missing required coordinate
refused30/30. Current FIT/CAL support re-read and exact refit digest
checked; five relevant support revocations detected. Same actor
groups across facet views, no extra independence claim.

|actual source read|calls|median packet+frame bytes|median read ms|coords|
|---|---:|---:|---:|---:|
|two per-facet packets|2|2,644|.780|4|
|one existing multi-facet packet|1|1,435|.407|4|
|full direct packet|1|1,858|.576|12|

Alternating read-method order across actors. Common full support
requalification/refit cost separate (median~.338s in fixture);
these are source packet reads, not whole-organism latency.
**Conditional payload saving** for a genuinely pre-existing partial
multi-facet packet (−22.8% bytes, same one call). Two separate facet
queries are worse than full direct, so prefer the latter where
available. No arbitrary HKB facet-filter API fabricated after training.
Current model remains detached numeric, not source authority.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.prepare_sparse_downstream_shards  --source /path/goa-chain-shards --out /path/goa-sparse-downstream
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_sparse_downstream --shards /path/goa-sparse-downstream
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_sparse_exact_span --shards /path/goa-sparse-downstream
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_sparse_hkb_facets
```

All actual source/target split SHA pins, FIT scores, held audit rows,
300 exact span proofs and real typed packet costs in artifacts.
Five tests cover exact fold-specific scaling/group CV, repeated group
weights, equal-budget dense, explicit missing coordinate refusal,
exact observed span and controlled actual HKB packet evidence.
No central/native edits. Conditional component worth studying, not
universal replacement for dense or mean controls.
