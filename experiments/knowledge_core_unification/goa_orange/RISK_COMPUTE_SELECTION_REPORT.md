# GOA-Orange · CSA-10: FIT-only risk/map-cost model selection

**Status:** detached empirical decision policy, not causal learning, not
HKB/native activation. The previous HAPT/WISDM experiments show a simple
mean is frequently a strong baseline, low rank sometimes preserves useful
geometry, and full affine can occasionally matter. Test whether a local
map choice based on FIT group behavior can justify additional complexity
without tuning on the held data or repeatedly querying independent CAL.

## Mechanism and budgets

Four fixed candidate families: actual target mean (d_target values, no
matrix multiply), compact reduced-rank ridge, best-FIT reduced-rank ridge
within full dense-map byte cap, and full grouped affine ridge. The selected
ranked model's omitted target complement remains **unknown**; its
mean/offset-filled numerical prediction is scored only as a candidate.
12D WISDM map budgets: compact rank<=2, **480 B**, full 1,248 B; 3D HAPT
compact rank<=1, **72 B**, full 96 B. Count actual numeric map bytes
(mean96B/24B respectively) and map multiply-adds (mean 0; rank2 48/ rank1
6; dense144/9). Shared WISDM normalization adds same 384 B; no HAPT
normalization storage. Arithmetic count is a structural inference-cost
proxy, not latency or organism energy.

Model risk is estimated using **nested whole-FIT-group outer folds**.
Every outer participant withheld from all numeric fitting and scaling;
inner FIT-only λ/rank selection reuses strict-final-fit fast selector
where applicable. WISDM known local activity uses shared known-FIT
normalizer, recomputed without the outer participant on every outer
fold; every scale-reference participant remains a FIT group and cannot
appear in CAL/HELD. For each outer group, compute empirical failure
fraction above fixed physical-angle or normalized-RMS tolerance, and
bounded normalized squared loss mean `min((error/tolerance)^2,4)`.
Average one vote per participant, not per repeated activity row.

Predeclare maximum empirical mean FIT failure .20 (risk preference,
not a confidence guarantee). If no budget-feasible candidate qualifies,
explicit FIT refusal; no CAL consumed. Policies:
- `risk_best_full`: minimum empirical loss among eligible full-budget
  candidates (ties prefer fewer bytes/ops).
- `cost_full`: smallest persistent numeric map then fewest multiply-adds
  among eligible full-budget models within one group-level SE of the
  best loss; SE is a model-complexity heuristic, no coverage guarantee.
- `cost_compact`: same rule but only mean/compact-rank algorithm under
  compact budget. The compact rank family is restricted to that budget
  even during FIT, not after seeing held outcome.

One model is selected before CAL. **No switching/fallback after CAL**
failure. Static fixed mean/compact-rank/best-rank/full receive exactly
the same **maximum** independent CAL budget and do not have the additional
FIT-risk refusal (stronger coverage controls). CAL actual group identities
are checked independent of all FIT/scaling groups and HELD groups; HAPT
support and direct-edge CAL are two views of the *same* 7 independent
participants, not 14 truth votes. WISDM each activity requires >=6
CAL participant groups; all CAL errors <= fixed threshold.

## Real data and design

Exact prior CSA04/05 public data scopes; no actual HKB calls or source
authenticity claims. HAPT 29 participants /174 unique events, 12 repeated
participant-disjoint FIT/CAL/HELD splits; known transition and held-edge
direct endpoint same-participant pairing (no held edge fitting). WISDM
51 participants /899 paired participant-activity groups, 6 repeated
20/15/16 FIT/CAL/HELD participant splits, 12 FIT and 6 held activity
contexts. Global geometry selection FIT known activities only; local
known activity additionally tested with same global FIT scale. Paired
phone/watch annotations not synchronized independent truth. Repeated
splits share actual public participants; count unique subjects honestly.

300 nested FIT families, 10,584 decision/evaluation records, sensitivity
thresholds HAPT 15/30/45°, WISDM normalized RMS 1/1.5/2. All final static
full/mean primary controls reproduce previous empirical qualification
results. Exact source SHA/digest and split seeds in evidence. No
FIT/CAL/HELD group-overlap refusal on these valid splits.

### Primary HAPT 30° (all held denominator 720 for each)

Values are qualified correct / served; amounts in parentheses are mean
numeric map bytes among served rows. FIT refusal counts for policy on each
72 panel task = 3; no FIT refusal on strongest static controls.

| Model/policy | Known transition | Held transition endpoint |
|---|---:|---:|
| Fixed mean | 439/450 (24 B) | 313/320 (24 B) |
| Fixed compact/best rank1 | 473/490 (72 B) | 376/390 (72 B) |
| Fixed full ridge | **493/510** (96 B) | **377/390** (96 B) |
| FIT risk-only full budget | 447/460 (66.3 B) | 331/340 (69.2 B) |
| FIT cost full budget | 428/440 (42.0 B) | 340/350 (47.3 B) |
| FIT cost compact | 428/440 (39.3 B) | 321/330 (41.5 B) |

Known transition cost policy is **dominated by fixed mean** (less correct
and more bytes). Held endpoint cost policy improves over fixed mean but
trades substantial coverage against fixed rank1/full, which qualify
more correct. At 15° FIT risk policy refuses enough to deliver *zero*
held-endpoint correct, while fixed mean/rank deliver 25/26. At45°
fixed mean outperforms all policies on held endpoint (617 vs598/599).
Too conservative FIT risk is not a universal applicability law.

Actual CAL rows consumed HAPT known: 504 by static vs483 by cost policy;
held endpoint 1,008 paired support+edge rows vs966. The additional FIT
refusals save some measurement attempts but cost useful coverage.
No retries, no extra independent CAL opportunities.

### Primary WISDM 1.5 normalized RMS (six overlapping actor splits)

Values qualified correct / served; map bytes among served for compact cost
policy. Denominator 1,131 known activity or 571 novel activity per direction.

| Context/direction | Fixed mean | Fixed compact rank | Fixed full | Cost compact | Cost compact B | FIT risk-only |
|---|---:|---:|---:|---:|---:|---:|
| Global known phone→watch | 859/865 | 807/815 | 775/783 | 825/831 | 408.4 | 776/783 |
| Global known watch→phone | 770/785 | 874/892 | 876/892 | 874/892 | 480.0 | 876/892 |
| Global held activity phone→watch | 361/364 | 313/316 | 330/332 | 329/332 | 388.6 | 329/332 |
| Global held activity watch→phone | 330/333 | 361/365 | 376/381 | 361/365 | 480.0 | 376/381 |
| Local known phone→watch | 1025/1035 | 1062/1068 | 1045/1052 | 1041/1051 | **150.6** | 1060/1068 |
| Local known watch→phone | 974/988 | 984/989 | 983/989 | 973/988 | 148.1 | 992/1005 |

- Global watch known cost policy picks compact rank for every split,
  874 vs full876 correct with 480 vs1,248B (-61.5%) and 48 vs144
  multiply-adds. But this is exactly fixed compact rank, so not an
  adaptation advantage. Global phone known and novel are dominated by
  fixed target mean (which is cheaper).
- Local phone known cost compact retains 1041 vs full1045 correct with
  150.6 vs1,248B (-87.9%) and ~6.8 vs144 map multiply-adds. Mean alone
  has 1025 at96B; fixed compact rank gives 1062 at366.9B average, a real
  quality-cost tradeoff. Cost compact chooses mean on 58/72 contexts,
  rank-small on14. Risk-only chooses more complex models and gets1060.
- Local watch known cost compact 973 vs mean974 with greater memory,
  dominated. Risk-only somewhat improves over full/mean at 992 with
  541.9B average, but higher served error count (13 vs full6).
- Novel reverse-device cost policy 361 vs full376, mean330; tradeoff,
  not a claim of unknown-context validation.

All WISDM1.5 policies attempted identical maximum CAL observations
(1,055 known /530 novel per direction); no retries/no extra validation.
Threshold sensitivity is decisive: at1.0 local phone FIT-risk-only 632
correct vs strongest fixed rank-best604, while cost compact 539, and
global phone FIT risk refusals lose coverage. At2.0 local watch cost
compact 1105 correct vs mean1089/full1080, whereas global phone mean
1095 beats cost1021. Do not select a threshold or policy by HELD result.

## Cost conclusion

Nested model family decision training is expensive: median ~234ms per
HAPT family and ~1,514ms WISDM family, ~305 seconds total local CPU
for all 300 family trainings (all threshold policies share them; don't
multiply the total by threshold count). Static means/full fits are
much cheaper than nested policy setup. Numerical memory/operation savings
above describe selected map *inference* only, not reduced total compute
or guaranteed wall-time. WISDM local/global use no HKB reader; HAPT no HKB
reader; direct physical observations only. The method is a useful
**conditional research diagnostic** about when to avoid complexity, not
a default GOA architecture upgrade. Fixed mean or fixed compact atlas is
often stronger; a future staged FIT-only sufficiency test could avoid
unnecessary expensive model-family fits without revisiting CAL.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_risk_compute_selection --descriptors descriptors.json --hapt /path/to/pinned/hapt.zip
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_risk_compute_selection -v
```

Five tests: exact constant target mean cheapest, rank1 candidate and CAL
conflict refusal without retry, inadequate FIT predictability refusal,
outer-held participant absent from scaling, and shared scale-reference
participant leakage rejected as CAL. Results compressed with SHA summary.
No native execution, no HKB/capsule defaults, no inferred target
complement promoted to factual geometry.
