# M37 — empirical composition uncertainty from independent raw source observations
Base Wave16 6358798, Orange M36 80918b0; implementation committed with M38.
Each qualified M30 alias has a third disjoint UQ source set16 before/after observations; neither raw geometry nor alias FIT/CAL uses them. Store residual mean and pair differences (independent measurement replicate), estimate trace and covariance cross-products without D×D covariance. For repeated alias occurrences count squared weights (same UQ reused); compare unguarded, noise-corrected point, isotropic heuristic, empirical pair cross-covariance variance, raw norm. Fixed engineering tolerance .15; not calibrated coverage guarantee or external source authenticity. Same current owner pin + local source proof required; explicit revision drops changed calibration only.

36 matched fresh panels seed37101/37109/37121 ×256/512D ×geometry noise .12/.30 ×UQ noise isotropic/rank2/shifted. 144 held each panel, composition sizes1,2,3,8. Correct/error threshold against synthetic independent true sensor effects, not UQ calibration.
|noise/UQ|none correct/wrong/refusal|point|iso|pair|raw|
|---|---:|---:|---:|---:|---:|
|.12 iso|863/1/0|863/0/1|859/0/5|857/0/7|822/0/42|
|.12 rank2|863/1/0|842/0/22|824/0/40|601/0/263|799/0/65|
|.12 shifted|863/1/0|144/0/720|144/0/720|144/0/720|144/0/720|
|.30 iso|595/269/0|581/14/269|475/0/389|442/0/422|272/0/592|
|.30 rank2|595/269/0|501/105/258|469/68/327|56/0/808|355/0/509|
|.30 shifted|595/269/0|135/0/729|47/0/817|31/0/833|0/0/864|

Pair variance gate eliminated all synthetic wrong admissions in these panels, but pays severe coverage loss under correlated/shifted sources. Raw norm comparator also zero wrong, covers more than pair under .30 rank2 (355 vs56), less under .30 iso (272 vs442). **No universal best gate**, no confidence guarantee, source shift detection/active evidence required; M38 uses risk ordering for targeted acquisition. All36 panels initially24 calibrated; changed-key UQ refused36/36, unrelated828/828 exact records. M40 exact batch cache separately. Unit source-revoke/seal test1/1. JSON M37_RISK_RESULTS.json.
