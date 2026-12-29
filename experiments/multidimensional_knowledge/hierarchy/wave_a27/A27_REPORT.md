# A27 sensory geometry preservation, independent synthetic analogue only
Fresh seeds599/601 each additive orthogonal/overlapping entangled, source A26 SHA1a851a99dd2e9538209db4bce68f9c1205c33accf52f9d246f240e24882021fc. Six abstract factors, six known values/new6 partial, validation unknown7/test unknown8, 72-dimensional raw sensor vector, independent source-nuisance shared within matched cue pairs. Same-source one-change witnesses linked across independent contexts, actual factor IDs not supplied to discovery, train-only label alignment afterwards. A26 robust discovery unchanged. Geometry comparators raw cosine, high-frequency random Fourier48 (sigma12 Gaussian directions on normalized raw), low-frequency sigma1 same directions, learned sensory PCA24/PCA48 fit unlabeled A sensor rows, typed shared PCA24 plus six residual rank4 witness subspaces orthogonal to shared, fixed sqrt(.5) weights (48D geometry; each per-axis sparse head shared24+own4=28D vs global48). Supervised rank4 upper. No native source copied or native coding equivalence; separate synthetic analogue. Raw geometry before head-standardization; frozen training feature scaling per encoder after. 
| mean four worlds geometry on heldout single replacement | raw | highfreq | lowfreq | PCA24 | PCA48 | typed |
|---|---:|---:|---:|---:|---:|---:|
| raw cosine mean | .8028 | .8028 | .8028 | .8028 | .8028 | .8028 |
| encoded cosine mean | .8028 | -.0009 | .8319 | .8165 | .8099 | .8142 |
| absolute cosine MAE | 0 | .8037 | .0458 | .0189 | .0094 | .0144 |
| raw near [.7,.9] mean (1413 pairs) | .8196 | .8196 | .8196 | .8196 | .8196 | .8196 |
| encoded near mean | .8196 | -.0017 | .8438 | .8358 | .8277 | .8327 |
| same source bank top1 | .7354 | .0029 | .4771 | .4155 | .6108 | .5229 |
| raw top5 neighbors overlap | 1 | .0118 | .4146 | .7530 | .8339 | .7945 |
Role-swap cosine MAE highfreq .6128 vs lowfreq .1209/PCA24 .0240/PCA48 .0108/typed .0156. High frequency destroys raw near geometry even though identical vectors deterministically map same; low frequency preserves mean cosine fairly but retrieval and supervised joint performance weak, cosine alone insufficient. Learned PCA48 best compressed raw geometry comparator; typed not Pareto dominance. 
Actual train labels A8000, B16 actual one-axis-labeled new values per head only, no guessed missing labels, separate old/new/unknown7 calibration and actual unknown8 test. Balanced LDA .1 shrinkage fixed, local exact per-axis partial stats; no query label/facet. 
| mean after partial update | raw | highfreq | lowfreq | PCA24 | PCA48 | typed sparse | typed global | supervised sparse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heldout full joint | .8423 | .0003 | .0765 | .6947 | .8003 | .7980 | .7997 | .4030 |
| new value recall | .9028 | .1557 | .4353 | .9113 | .8972 | .9283 | .8970 | .8920 |
| unknown leaf false accept | .2155 | .1250 | .2273 | .2800 | .2680 | .2642 | .2727 | .2475 |
| old retained correct axis entries |23311/23366|3332/3983|16678/17185|23101/23231|23219/23310|23226/23324|23215/23310|21462/21812|
| inference bytes |25680|31056|31056|22608|44880|38160|44880|15888|
| stats bytes |280320|131712|131712|38400|131712|50112|131712|2880|
Typed sparse saves statistic memory compared matched global48 and slightly boosts new recall but not heldout joint; raw strong full head best joint and lower inference payload than encoded matrix (higher stats). No broad performance claim; encoder timings per geometry panel in raw. Unknown leaf test8 false accept often violates validation .15; typed not robust OOV. 
Separate role attribution using actual learned raw factor subspaces (same unnamed witness training+train alignment): typed raw heldout factor axis raw .9407/two-view accepted .8390; unknown-value factor accepted .8205; highfreq learned .1685/.0008 and unknown .0018. Grouped PCA .3067/.1505; supervised .9830/.8788. Typed role-swap (same unordered values, two slots changed) false single-factor accept .4103, multi-change .2608, conflicting witness .0047, nuisance0. Stronger view agreement still cannot safely accept single-factor interpretation of role inversion. Highfreq refusal mostly absence of signal, not desirable confidence. 
All192 actual partial-head updates other-head G/b/W bytes exact; independent replay maxΔ1.5632e-13. Actual26.1190s, internal RSS258312KiB/external sampled258532KiB, cap600, 2/2 focused tests PASS. Generic synthetic result supports geometry-preserving encoder investigation but not native causal diagnosis. No real paired corpus, no native/default/remote changes. 
Durable A27_experiment_a27.py SHA256 459ac1224d8371c136b00c9efdfc2962dca6ee41fbbdfaa677011bc3e32f225d, A27_test_a27.py SHA256 b2cff0c26e904a9ba8bb2ff0e64fd9e8da6bb833a0746e1667235734c1bd. Prereg A27_preregistration.md frozen, exact raw aggregate gzip/base64 A27_raw_waveA27.json.gz.b64 decompressed SHA256 bb8cb851ed7ddf33084f745c007a484aa6fbe19da8e494d5e02d4c28b6206607. Readback checked; no source publication.
