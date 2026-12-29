# CA3 Fix: isolate competition of old and new decoder columns (native CPU)
2026-12-29. Known diagnostic seeds 1913 and 1921; same native 4x256, c91c016e/a352312e source, full GPT2 BPE vocabulary (50,257 tokens). No new efficacy replication. Prior [old/new STOP cross](../old-new-stop-cross/) established that restoring A+EOS fails at B360 while whole pre-B W restores A8/4. Here we isolate the two B columns and measure a fixed interpolation. All interventions are temporary same-owner native free-generation probes, not training changes, gating or production defaults.

## Actual free completion (target + native EOS; each A/B out of 8)
| B360 intervention | 1913 A/B | 1921 A/B |
|---|---:|---:|
| Native stock | 0/8 | 0/8 |
| Old B columns only | 0/0 | 0/0 |
| Old B columns + EOS | 1/0 | 0/0 |
| Old A + B + EOS (five columns) | 8/0 | 4/0 |
| Old A/EOS; retain 25% of actual B column update | 8/0 | 4/0 |
| Retain 50% | 8/0 | 4/0 |
| Retain 75% | 7/2 | 4/0 |
| Historical native old A+EOS only | 0/8 | 0/7 |
| Historical native full pre-B W | 8/0 | 4/0 |

Both A gates A8/8 (four new lexical heldouts), identical historical B stock. Every B360 panel first position eventful; all 32 queries choose EOS immediately when only the new B columns revert (0/0 is **not** absence of spikes). Joint five-column change reproduces all 32 historical full-W raw token decisions and finish reasons even though the other 50,252 columns remain post-B. This establishes sufficiency of these five columns to reproduce the observed full-W endpoint, not that every column individually is necessary, nor that remaining columns have no influence in other cases. 1913 75% interpolation retained 7 A including 3/4 heldout and learned 2 B, both heldout; 1921 75% retained 4 A and zero B. No joint gate passes. On 1921, even full W or all-five reversion gives only tan; old red distinction remains lost in the evolved native read. No global weakening is a general remedy.

## Detached onset interpolation (separate from native free generation)
Using only verified actual B360 first-position reads, fixed A/EOS at pre-B and sweep the fraction of the actual B update over 21 points. All 672 recorded rows qualify exact native stock score reconstruction. At the physical 0/.25/.5/.75 fractions, detached predictions equal the corresponding actual onset full score hash (128/128). No heldout-tuned fraction is deployed, no assertion about EOS/continuation at unrun fractions.
- 1913 0–0.70: A8/B0 first token; 0.75 A7/B2; 0.80 A6/B8; 0.85 A5/B8; 1.0 A0/B8.
- 1921 0–0.75: A4/B0; 0.80 A3/B2; 0.85 A1/B8; 1.0 A0/B8.
This exposes a narrow and seed-dependent score tradeoff rather than a universal multiplier. A joint A8/B8 onset was absent on the fixed 21-point grid.

## Exploratory family-provenance diagnostic (detached, not a policy)
Train-only map of the selected actual CA3 pole ID to A/B based on eight B360 trained prompts; eight different lexical objects held out. Actual selected poles classify 7/8 (1913) and 6/8 (1921): all eight old heldouts across seeds map to old family, three new heldouts map to old poles. Normalized decoder-read family centroids classify 7/8 and 4/8; train-only nearest cosine exemplar 7/8 and 7/8. No target-conditioned native output or heldout fitting. This indicates important coarse identity survives upstream of W, despite A0/8 native free generation. Neither diagnostic is reliable enough to hard-mask logits. Future prospective mechanism: train-only qualified memory identity to regulate relative credit/competition with abstention when ambiguous, plus structural retention of old native feature geometry. Require both A and B generalization, native EOS and matched controls, not just class identity.

## Audit
391 actual native free queries; 3060 actual eval ticks; 1440 native training ticks; 280 scored updates. 25 exact free panel restores, 12 exact W intervention restores and one quiet2 retry restore; 391/391 actual source and cue receipts. All 192 W-cross first-position input and score reconstructions qualify, all native read hashes identical across same-owner W interventions. Historical stock 199/199 raw decisions, full rank, EOS, ticks exact. Both guards exit 0 (~1.55 GiB peak RSS each). Source/read-reconstruction checks and detached/native cross parity in audit.py, route classification in route_diagnostic.py. Raw receipts gzip + SHA256SUMS; summary.json and route.json. No GPU or main modifications.
