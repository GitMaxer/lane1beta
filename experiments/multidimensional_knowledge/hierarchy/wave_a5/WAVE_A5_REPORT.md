# A5 frequency-balanced shared/private semantic geometry — measured mixed outcome

24 actual fresh runs seeds239/241/251 × two sensory worlds × two old/new imbalance × two sensor phases, 1184 labels/512D, all independent A4 generator splits. 4/4 deterministic tests, actual one thread82.594s peakRSS273180KiB. Same A4 numeric inference payload cap4,045,648B. Explicit supplied label taxonomy facet grouping for private heads; no hidden input factor/role labels in inference. Random equal-size output partition control. No native/source/public changes.

## Main result

High-order withheld leaf microF1 averaged across all24 (independent multi-label thresholds):
| Model | Global validation threshold | Same per-group validation calibration | Rare leaf F1 | Novel leaf F1 | Old leaf F1 | Min-facet macro |
|---|---:|---:|---:|---:|---:|---:|
| Dense | .525 | **.842** | .761 | .770 | .998 | .890 |
| A4 unweighted reuse | .276 | .430 | .283 | .327 | .757 | .398 |
| Balanced shared reuse | .407 | .431 | .253 | .293 | .825 | .440 |
| Mixed facet shared/private | .375 | .418 | .134 | .176 | **.934** | .543 |
| Mixed random partition | .365 | .412 | .136 | .177 | .926 | .527 |
| Mixed protected | .370 | .414 | .134 | .176 | .930 | .536 |

**Independent output group calibration is a major general finding**, especially for strong dense: global frequency-dominated calibration seriously depressed rare leaf recovery, even when representation unchanged. All models receive same group validation rule, not candidate-only gain. Balanced spectral objective improves global scores but per-group calibration largely closes its high-order advantage over unweighted; rare/novel support fails. Mixed preserves old knowledge better at same payload but further sacrifices rare/new, only slight genuine grouping improvement over random. Dense remains far superior. All high-order full exact0. Parent high-order micro mixed .389 vs dense .543/unweighted .529; coarse membership quality also drops, not free transfer.

## Condition-level meaningful retention / failure

Stationary entangled new-heavy: old leaf mixed .832 vs unweighted .571 and dense .998, high-order .467 vs .460/dense .978. Nonstationary entangled new-heavy: old mixed .905 vs .747/dense .998, high-order .269 vs .257/dense .910. Additive stationary new-heavy high-order mixed .678 vs unweighted .786/dense .995; nonstationary new-heavy .470 vs .619/dense .978. Actual old original vs shifted/new/test, per-facet and rare support receipts in raw_waveA5.json. This is measured retention/growth tradeoff, not evidence that local geometry generalizes novel concepts at scale.

## Exact identity, payload, timing

Mixed common64 axes; 9 private groups38 old+30 new=68 each (each group scores X using shared and own private coordinates, *no supplied active input group*). Old common/private basis bytes, coordinate prefixes and semantic index IDs exact24/24. Protected old active-label anchors (eight actual old observed rows) max error2.665e-15; not bitwise exact logits, and calibration thresholds can still alter decisions. Exact old coordinates do not guarantee heldout scores or memory content.

Numeric inference payload mixed4,024,608B vs shared4,045,648B, dense4,859,136B; common resident update stats6,964,488B plus temporary matrices/metadata not included. Direct 512-row high-order median3 batch prediction mean dense6.59ms, A4 unweighted6.16, balanced shared5.75, mixed facet9.58, random9.69, mixed protected9.83. Mixed fit431ms vs A4 167ms, balanced234ms, dense16.9ms (prior basis construction included for axis models; common stats excluded). No mixed speed promotion; balanced modest latency/payload improvement but large quality defeat.

## Next distinct hypothesis

Given observed group-threshold effect, separate representation **ranking** from membership **decision calibration**. Test a learned train-only cardinality and confidence-gated within-facet competition on heldout groups, with equal structural prior for dense and geometry controls and negative variable-cardinality/ambiguous facet world. It is not legitimate to always force one leaf in multi-label semantic knowledge. If training robustly supports exclusive group, use conditional observed membership evidence and allow abstention; otherwise multi-label scoring remains. Also explore new/old conditional calibration or private axis allocation by actual rare/new support, rather than treating fixed equal private budgets as optimal. Do not select any of these on current heldout results; fresh prospective panels required.

No main integration or semantic/native claims. Stable coordinates and old retention useful, but quality gap requires actual algorithmic changes.
