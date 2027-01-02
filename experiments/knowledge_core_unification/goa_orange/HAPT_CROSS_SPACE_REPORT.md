# GOA-Orange · CSA-04: real held-participant / held-transition applicability

**Status:** detached empirical physical-geometry test, no HKB authentication,
no native organism result, no semantic generation. This directly challenges
CSA-01/02's favorable synthetic rigid worlds with real, heterogeneous
participant sensor orientations.

## Data and scope

Reyes-Ortiz et al., [Smartphone-Based Recognition of Human Activities and
Postural Transitions](https://doi.org/10.24432/C54G7M), UCI (CC BY 4.0).
The archive pin is
`4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`.
Reuse the repository's existing `orange_morphogenesis.hapt_observed_transitions`
reader: select one observed, well-bounded event for each complete participant
and each of the six labeled static-posture transitions (stand/sit/lie).
29 participants × six = 174 unique actual events. Each vector is the
unit mean 3-axis acceleration of the static before/after 64-sample (1.28 s)
window, a gravity-orientation proxy. **No gyroscope or during-transition
motion input**. The target after vector is only a prediction target.
The transition context label is given, not discovered.

Twelve deterministic splits of 12 FIT, 7 CAL, 10 HELD participants, disjoint
**within** each split. The same 174 events recur in different splits;
720 held event evaluations are not 720 unique or independent observations.
Store split participant IDs and exact source segment identifiers in the
evidence. Participant identity can match observations across views but
does not make two windows from one actor independent truth witnesses.
This is a numerical empirical benchmark on the real source, not a set of
new HKB factual records.

## Known transition contexts: test whether local geometry helps at all

Fit models on each labeled transition's FIT participants. Compare identical
3D input and common 96-byte affine-map interface: simple target mean
(only three effective values), identity (no learned values), proper
SO(3) rotation, rigid O(3)+translation, bounded robust rigid, affine ridge
selected on FIT-only leave-one-participant-out, and shuffled participant
pairings within the same transition. Global pooled controls use all six
permitted contexts from FIT, more rows but one map. Independent validation:
ALL CAL participant errors must be <= the fixed angular limit, never
trimmed. A failed gate supplies no result; held errors still reported
diagnostically. 15°, 30°, 45° limits reported, primary 30°.

| Known context model | Mean angle over all 720 held evaluations | 30° CAL-qualified panels / 72 | Correct qualified / 720 | Served / 720 |
|---|---:|---:|---:|---:|
| Identity | 69.96° | 0 | 0 | 0 |
| Target mean | 15.14° | 45 | 439 | 450 |
| Global ridge | 30.79° | 21 | 198 | 210 |
| Local SO(3) | 23.60° | 25 | 227 | 250 |
| Local rigid | 16.99° | 35 | 323 | 350 |
| Local robust rigid | 20.13° | 32 | 291 | 320 |
| Local affine ridge | 14.23° | 51 | 493 | 510 |
| Same-budget shuffled local ridge | 16.23° | 48 | 461 | 480 |

Robust rigid has one rank/support refusal (invalid predictions counted as
180°), mean 17.87° on its 71 fit-qualified panels; SO(3) has two fit
refusals. Neither beats simple mean on this empirical task. Matched
local affine ridge adds modest value over the strong mean and pairing-shuffle
controls; at 30° it serves 493 correct versus 439 and 461 respectively.
At 15° the mean wins (81 vs 64 correct) and at 45° mean wins (650 vs 638);
do not promote local ridge universally.

## Genuinely held transition edge

For each of six directed transitions A→C, remove all direct edge
observations from fitting. The supplied, explicit path A→B→C through the
remaining static posture gives two support transitions. This is no graph
search. Two types of candidate:
- Compose separate fitted support operators in their explicit order.
- **Direct endpoint interspace atlas:** match the same FIT participant's
  A-before endpoint from the first support domain and C-after endpoint
  from the second support domain. Fit one map between paired participant
  anchors, without the held direct transition's data. Uses **12 paired
  rows / 24 support endpoint views, 96 map bytes**, versus 24 paired
  rows / 48 endpoint views, 192 bytes for two-map composition. Strong
  shuffled participant match control has the same inputs/budget, and
  target posture mean uses the very same C-after support samples.

Both strict support-context CAL and a separate independent **new-edge**
CAL may be required: the latter uses the held transition's CAL
participants solely to *test* applicability, not train or select.
Report support-only as an actual unseen-edge candidate diagnostic;
report both gates for a stronger edge-specific qualification. The new
edge is not a zero-shot validated law merely because support edges pass.
HELD people are independent from both fitting and CAL.

| Held-edge model | Mean angle (all 720) | 30° support-only correct / served | Both CAL gates: correct / served (all 720 denominator) |
|---|---:|---:|---:|
| Target posture mean | 16.388° | 408 / 450 | 313 / 320 |
| Two-map ridge path | 15.973° | 311 / 340 | 208 / 210 |
| Two-map rigid path | 20.45° | 138 / 160 | 57 / 60 |
| Two-map robust path | 24.40° | 136 / 150 | 56 / 60 |
| Direct endpoint rigid atlas | 20.08° | 345 / 390 | 174 / 180 |
| Direct endpoint robust atlas | 22.56° | 366 / 420 | 191 / 200 |
| Direct endpoint ridge atlas | **15.969°** | **473 / 510** | **377 / 390** |
| Shuffled endpoint ridge atlas | 17.839° | 378 / 420 | 270 / 280 |

The direct endpoint atlas has the same mean error as the chained ridge
path but half its map footprint/fit rows and better qualified coverage.
It obtains 377/720 correct vs 313/720 of simple mean (8 of 12 splits win,
2 tie), 208/720 chained ridge (11 wins, 1 tie), and 270/720 shuffled
participant alignment (9 wins, 2 ties) at **this** 30° criterion. The
tradeoff matters: its admitted precision 377/390 = 96.7% is lower than
mean 313/320 = 97.8% and path 208/210 = 99.0%. The stricter extra CAL gate
removes 120 potential served results from the support-only direct map.
If only new-edge CAL is required (ignoring component CAL), path ridge
serves 454/470 correct vs endpoint 434/450 and mean 386/400. The endpoint
advantage is conditional, not universal: at 15° limit it
qualifies only 17 correct vs 25 for mean, and at 45° it yields 560 vs
617 for mean. Shuffled matched inputs are a meaningful control showing
participant anchor alignment matters here. Do not equate any of these
estimates with factual source authenticity or new causal law discovery.

## Efficient FIT-only ridge selection

A conventional scalar leave-one-out grid solved eight fractions for
each FIT fold. The optimized `ridge_selection.select_batched` builds
same-fit-fold centered Gram and cross matrices, preserves each fold's
own covariance scale, stacks the seven positive-regularization solves,
keeps the original scalar least-squares zero-fraction path, and returns
the **exact original final scalar fitted matrix** for the selected
fraction. Machine-precision score ties, numerical failures or a
workspace budget overrun fall back to the scalar reference. No held
or CAL values enter model selection; mathematical solve count is not
reduced, only dispatch/stacking overhead.

Actual HAPT model instances (local matched, local shuffled, endpoint
matched/shuffled, pooled all, pooled other edges): 372/372 exact
selected fractions and fitted matrices, three repeats/applied order
alternation = 1,116 exact comparisons, no fallback on these inputs.
All 1,296 earlier held-angle output rows were exactly reproduced when
substituting the batched selector; endpoint rows are new.

| FIT case | Paired FIT rows | Median scalar → batched CPU ms | Median per-instance speedup | Extra logical batch workspace (not RSS) |
|---|---:|---:|---:|---:|
| Local matched | 12 | 8.53 → 1.53 | 5.51× | 37,296 B |
| Endpoint matched | 12 | 8.35 → 1.51 | 5.42× | 37,296 B |
| Endpoint shuffled | 12 | 8.24 → 1.48 | 5.62× | 37,296 B |
| Local shuffled | 12 | 8.33 → 1.53 | 5.57× | 37,296 B |
| Other edges pooled | 60 | 43.05 → 6.16 | 6.84× | 465,840 B |
| All edges pooled | 72 | 57.64 → 8.68 | 6.83× | 642,816 B |

This is isolated local CPU wall-clock, not HKB or organism acceleration.
The same numerical map uses 96 bytes after fit, and the temporary
batch workspace trades memory for speed; it is bounded with fallback.
This empirical experiment uses no HKB calls (0), no runtime/decoder
change, no fabricated independent source claims. Simple means remain
valuable controls and are much faster.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hapt_cross_space --hapt /path/to/pinned/hapt.zip
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hapt_ridge_selection --hapt /path/to/pinned/hapt.zip
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_hapt_cross_space experiments.knowledge_core_unification.goa_orange.test_ridge_selection -v
```

Compressed complete evidence and small summaries accompanying this report.
The dataset itself is not added. No automatic native map activation is
recommended. A possible next stage would compare endpoint transfer across
devices/participants on independent source partitions and independently
measure applicability, not merely increase geometric complexity.
