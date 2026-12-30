# A8 confidence-qualified rare prototype overlay on compact dense readout

24 fresh seeds307/311/313 × nonlinear variable-cardinality saturating/occluded × balanced/new-heavy × stationary/nonstationary. Same A7 controlled generator with actual rare four-shot and independent unknown validation/test categories. 3/3 tests, one CPU thread wall87.718s peakRSS294320KiB. All32 designated rare categories selected by actual train support1..8 (indeed exactly32); no query role/facet target. No native/source/public changes.

## Main Pareto result

Dense float32 base remains unchanged for every common/coarse prediction; overlay only adds scarce label predictions when normalized observed train-negative prototype score exceeds calibrated confidence. 16/24 conditions eligible using fixed validation gate >=4 true additions, precision>=.50, unknown-only extra <=.05/facet; 8 explicitly abstain. No test threshold tuning. Every one of24 conditions across six evaluated panels preserved all non-scarce outputs exactly and removed0 base predictions.

Actual average leaf micro/macro F1, rare macro:
| Heldout | Dense32 | Hybrid | Full generalized A7 prototype |
|---|---:|---:|---:|
| Old original | .8622/.8535/0 | .8619/.8535/0 | .7944/.7802/0 |
| Old shifted | .8247/.8108/0 | .8242/.8108/0 | .7187/.7049/0 |
| New | .8233/.7875/0 | .8238/.7905/.0914 | .7366/.7054/.1454 |
| High-order | .7117/.7199/0 | **.7149/.7237/.1119** | .6652/.6419/.1865 |
| Explicit rare | .6771/.7139/0 | **.6831/.7174/.1037** | .6391/.6433/.1808 |
| Unknown-containing | .7112/.7211/0 | .7121/.7240/.0899 | .6410/.6496/.1570 |

Actual high-order rare additions914 true/261 false (precision .778), explicit rare1421 true/191 false (.881); new237/139, unknown300/168. Old panels add no actual true (rare are novel) and66 old original/115 shifted false. Small real tradeoff; not zero-forgetting claim. Unknown-only refusal .8785 vs dense .8802, mixed known recall exactly .8142, mixed false extra .1551 vs .1528. Full prototype unknown mixed recall .685, false extra .2144. Hybrid preserves dense's useful broad signal while adding a qualified subset of rare capacity.

Concentration: all12 saturating conditions enabled, only4/12 occluded. Saturating explicit rare macro .147–.283 by condition; occluded .000–.016, including nonstationary balanced all three abstain. Thus gain is strongly bounded by sensor evidence; guard protects most severe failures. Not universal prototype or category discovery.

## Strong compressed dense control and actual memory/cost

Numerical inference payload including thresholds/class seen metadata:
- Dense float64 4,869,632 B (outside cap upper bound).
- Dense float32 2,440,064 B; dense int16 per-column symmetric 1,230,016 B.
- Hybrid 3,142,536 B, ndarray+object header estimate3,144,136 <4,045,648 cap.
- Full generalized/naive prototype3,914,752 B, header estimate3,916,032.

Float32 actual max high-order score error1.407e-6 vs float64, int16 .0002096; minimum decision agreement .99999835/.99999010 under each separately calibrated threshold (not bit exact), measured classification metrics essentially identical. This is a powerful cheap dense baseline; do not compare only to uncompressed double. Hybrid actual direct prediction plus threshold mean median3 512-row high-order batch3.822ms vs dense32 3.060/int16 3.123/dense64 6.920/full proto8.644. Hybrid fit293.94ms incl dense solve + raw local stats/axes/rare columns vs dense17.51ms (common affine stats excluded); full generalized proto186.36ms and naive182.57ms (reuse local stats/axes). Actual training resident local moment/sum arrays12,607,488 B plus affine stats6,964,488 B; inference budget does not mean tiny training memory.

## Decision

A8 is the best controlled *quality-preserving rare overlay* so far: modest global F1 increase and genuine rare macro gain at 67% eligible conditions, while preserving all common/coarse decisions and using compact actual payload. Not strict Pareto domination of FP32/int16 dense because memory/latency/old false extras increase. Dense base is strong, severe occlusion gives mostly refusal. No production promotion, no natural role/semantic claims, no native execution. Next hypothesis should improve rare confidence and calibration by actual independent source context/phase support, especially prevention of false additions when rare categories absent, with fresh preregistered tests and same total budget.
