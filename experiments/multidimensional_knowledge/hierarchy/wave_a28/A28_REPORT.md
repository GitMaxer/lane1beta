# A28 measured repeated-source sensory geometry
UCI Mice Protein Expression, Higuera/Gardiner/Cios (2015), DOI10.24432/C50S3Z, CC BY4.0, exact CSV SHA25686dc3961c391df56c98d86757f779ae04e19229f12d9835ca084d01de22a10e5, same source as A16. 72 recorded mouse entities each15 actual protein assay measurements,77 numeric features,1396 missing individual feature entries, exact view suffix1..15 and consistent labels verified; these are repeated measured views of a known source, **not** known equal physical conditions, intervened factors or independent populations. No raw measurements/IDs or biological/clinical claims. Eight fresh heldout composite rotations (A16 class assignments, original seed+5001), all views held together per mouse; old train24 mice, separate unknown-val complement, two actual unseen-combo B mice, remaining unknown test held out, 144 repeated old heldout mouse observations and56 unknown test individuals across rotations. Source scaler median imputation/mean/std fit old train mouse views only. Geometry gallery first actual recorded view per heldout mouse,14 remaining actual views as queries; no synthetic noise or row-level label leakage. 
Raw standardized cosine reference; random Fourier32 high sigma12 and low sigma1 exact same directions; PCA16/PCA19 from old train actual sensor views; paired covariance via within-source scatter and between-mouse mean scatter, within shrink .2, generalized eig16 and orthogonalized span; typed shared PCA16 plus3 actual observed TRAIN binary factor mean-difference residual directions (supervised, not unnamed discovered), per-axis sparse17 or global19. Train covariance example within trace26.023/between50.977, ranks76/23 (small groups). 
| mean eight rotations | raw | highfreq | lowfreq | PCA16 | PCA19 | paired whitened | paired orthogonal | typed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| same-source encoded cosine | .6270 | .0048 | .7116 | .6232 | .6246 | .9293 | .9233 | .6250 |
| raw same-source cosine MAE | 0 | .6356 | .1124 | .0388 | .0337 | .3027 | .2970 | .0363 |
| encoded near [.7,.9] mean (687 repeated query observations) | .8110 | .0124 | .8213 | .8309 | .8298 | .9562 | .9531 | .8308 |
| same source gallery top1 | .7863 | .0363 | .6148 | .6834 | .7023 | .9827 | .9810 | .6943 |
| raw top5 neighbors overlap | 1 | .2071 | .5862 | .8941 | .9078 | .6335 | .6502 | .9037 |
| cross-source mean cosine | .0304 | -.0001 | .3959 | .0281 | .0285 | .0495 | .0498 | .0289 |
Actual measured evidence high frequency collapses relative similarity (raw standardized near .811→.0124). Paired covariance improves source identification strongly but changes raw similarity, worse cosine MAE/top5 overlap. PCA19/typed preserve geometry better; lowfreq mean similarity alone doesn't ensure retrieval. Cross-source comparisons by number equal recorded factors in aggregate raw, no claim of causal domain features or native coding. Repeated query views not independent entity samples.
Downstream mouse-level mean of encoded 15 views, old-train aggregate scaler frozen; balanced LDA .1 shrinkage fixed, actual two B mice only TWO actually observed axis labels each; missing NaN and child label withheld. Child admission only initially seen full composite and matching inferred axes, fixed pre-B validation cap .15 unknown FA, no heldout selection.
| model | initial→after unknown all axes correct + child refusal (/56) | known exact composition (/144 pooled) | old same-arm retained | unknown child FA after |
|---|---|---|---|---|
| raw |10→20|91→81|348/365|.0871|
| highfreq |2→3|27→27|207/221|.0536|
| lowfreq |3→9|61→66|306/319|.0429|
| PCA16 |4→8|80→74|338/352|.0692|
| PCA19 |7→13|84→86|349/362|.0714|
| paired whitened |5→14|95→93|365/371|.1406|
| paired orthogonal |5→13|96→93|367/373|.1585|
| typed sparse |7→13|93→87|355/366|.0871|
| typed global |4→12|92→85|351/364|.0513|
Paired identity retrieval strongest, known composition retention stronger, but unknown composition raw20/56 vs paired14, false child accept higher; no one geometry universally best. Typed sparse no clear advantage vs matched PCA19 or typed global, old labels supplied so not axis emergence. Stats raw149760B/inference6824, paired7752/12776, PCA19 10560/14816, typed sparse8640/14720. Actual full 72×15 view encoding batch mean paired whitened .712ms, PCA19 .520ms, highfreq3.147ms, raw passthrough negligible, no broad hardware claim. All72 missing head W byte unchanged, independent replay maximum delta1.0126e-13. 2/2 tests PASS, actual1.1965s internal RSS151248KiB/external sampled151324KiB, cap600. No native/default/remote changes. 
Durable A28_experiment_a28.py SHA256 a457bba89f3576f21ab640a83bf80666a843a14cb136f6082e67f2010e39d982, A28_test_a28.py SHA256 8a0802ce59ccbcbdb189f5c81cdc8407a48cd99b47ba9784ca1a07e33ecb848c, prereg A28_preregistration.md frozen, exact raw aggregate gzip/base64 A28_raw_waveA28.json.gz.b64 decompressed SHA256 75f1d2d4160d396f5957f28538722e96dc6a433c7abf8e2974ab6dcb021ddb26. Readback checked; no raw source publication.
