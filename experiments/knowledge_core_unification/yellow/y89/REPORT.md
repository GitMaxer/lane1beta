# Y89: robust margin bound with empirically estimated drift radius
Y88 source-only drift map improves average geometry but not
reliable sign. For any actual feature q in Euclidean radius r
around predicted feature xhat, exact linear decoder bound:
  min_j [xhat·(w_t-w_j)-r||w_t-w_j||] <= m(q)
  <= min_j [xhat·(w_t-w_j)+r||w_t-w_j||].
All full50,257 rivals, not shortlist. Radius is only empirical
training-source calibration, NOT proof actual future q lies in ball.
Nested context leave-out: for each of4 unseen source contexts,
fit on remaining27 original acquired source pairs; calibrate
max residual from inner leave-one-context-out 18 train /9
calibration, 27 total calibration residuals. Test on9 actual
current read probes. Same exact current W and source pairs
Y72 slab phase3; no held wrapper target, no authority or W edit.

| Predictor | Empirical radius coverage /36 | Positive certified | Negative certified | Radius range |
|---|---:|---:|---:|---:|
| Identity |35|0|0|1.400–1.451|
| Mean correction |35|0|0|1.198–1.258|
| Ridge .1 |36|0|0|1.170–1.269|

Bounds contain every actual in-ball margin, but no sign certified.
Even this empirical radius cannot justify skipping actual source
read or replacing with approximate feature. Three focused
mathematical tests include random in-ball samples and invalid
radius. Negative result: keep actual source validation and refresh,
do not add inference shortcuts. Could preserve as offline
uncertainty analysis only.
