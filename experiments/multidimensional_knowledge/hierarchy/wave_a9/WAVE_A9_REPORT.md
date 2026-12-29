# Wave A9 | measured public handwritten image replication

Local sklearn 1.8.0 bundled `load_digits` data, SHA256 compressed bytes `09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22`. 1,797 actual 8x8 images, classes 0–9, integer 0–16. Official sklearn docs https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_digits.html identify this as a copy of the UCI test set. Original source: Alpaydin, E. & Kaynak, C. (1998), Optical Recognition of Handwritten Digits, UCI, DOI 10.24432/C50P49, CC BY 4.0, https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2B. Dataset includes 13 original test subjects, but bundled array has no writer metadata. No external fetch, no text/semantic hierarchy claim. Contiguous 32-row groups split disjointly and duplicate content groups merged (zero exact duplicate rows); no writer-level disjoint claim.

Fixed seeds331/337/347; rotated old5, rare2 at exactly4 observations each, unknown-val1 and unknown-test2 disjoint classes; train-only old feature scaling frozen. 400 old +8 rare same training rows for all models, validation/calibration disjoint from test. 64KiB numeric model cap. Hybrid overlays rare conditional prototype ONLY when balanced logistic refuses, validation precision>=.75 and additional unknown-val accept<=.05; min2 true, else disable. No heldout tuning.

| model | rare macro F1 | known macro F1 | old macro F1 | unknown false accept | coverage | payload B |
|---|---:|---:|---:|---:|---:|---:|
| balanced logistic | .6539 | .8009 | .8597 | .2562 | .7470 | 4686 |
| hybrid | .7689 | .8338 | .8597 | .2562 | .8027 | 5770 |
| conditional prototype | .7752 | .7575 | .7504 | .1220 | see raw | 4686 |
| centroid | .7823 | .7360 | .7175 | .1008 | see raw | 4630 |

Hybrid validation eligible2/3. Test rescues27/0 correct/wrong additions in seed331,0/0 seed337 disabled,21/8 seed347. Total48 correct8 wrong, NO added unknown accepts; ALL already accepted balanced base decisions preserved, old before-correct retention534/548 both. Raw ranking hybrid remains base, no claim of ranking gain. Accepted known accuracy .9922→.9842. Rare raw macro F1 .8664 base, .9291 conditional; rare accepted correct .4990→.6617 hybrid. Batch (~430 test rows) predict .0943ms base, .1520 hybrid, .0551 conditional, .0721 centroid, .8984 exemplar. Global old/rare/unknown trade-off persists; no strict dominance. Unweighted logistic rare F1 .1747, balanced ridge .5565, exemplar .5468. All methods below cap.

3/3 tests PASS (0.055s); experiment 0.108408126s internal; peak RSS153376KiB. Real small image benchmark only. No native language/learning, writer-level split or open-world generalization claim.
