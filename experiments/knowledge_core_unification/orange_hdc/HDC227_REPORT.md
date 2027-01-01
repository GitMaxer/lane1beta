# HDC227 — score anchor residual without target labels on actual archived drift

Three complete native archives: raw HDC22 seed8921 and raw/signed seed9081 (last two share seed), original initial TDR sources, 67+69+68=204 actual scored local credit updates replayed with original pre/post score/changed-column receipts exact. Per run 6 A6 and 12 B3 actual eventful first feature SHA, complete 50,257 FP32 score SHA and winner verified. All actual A6 full answers 6/6; raw B3 full answers A3/6 and signed A6/6. No physical replay and no newly generated EOS.

Fit on four A TRAIN source queries only: centered full-vocabulary old A6 score minus current B3 score, factorized rank4 kernel regression. No target answer/teacher ID or winner is used in fit. Fixed ridge lambda .01 mean squared singular value. Archive target measured only to evaluate first winner. Known source groups supplied for local use, not proven live authority.

| Actual archived owner | stock first A/B | ridge repair first A/B (global diagnostic) | held A stock→ridge | held centered score RMS stock→ridge |
|---|---:|---:|---:|---:|
| raw8921 |3/6,6/6|6/6,6/6|1→2/2|.037064→.000610|
| raw9081 |3/6,6/6|6/6,6/6|1→2/2|.022059→.000552|
| signed9081 |6/6,6/6|6/6,6/6|2→2/2|.020042→.000314|

Both raw owners transfer to held wrappers in this fixed source cohort, leave-one-training-wrapper-out 2→4/4 each. **Leave entire context out still only3/6 for both raw owners**; correction is not generalizable to a previously uncalibrated context. Frozen A6 W alone loses all new B first winners and fails on raw8921 A; mean residual harms B in raw8921 (3/6) and does not restore all A in raw9081. One-position shuffled paired control A3/6,0/6,3/6 across the three runs. Fixed L1≤2/nearest cos≥.90 gate allows the actual calibrated A rows (L1 ~.996); this is not universal safety. Synthetic held perturbation at relative L2=.025 retains2/2 first winners in all ridge arms, not actual physical perturbation. Thin full-vocab FP32 hypothetical payload at rank4 =4×(516+50,257)×4=812,368 B before additional metadata/U factors, not actual measured RSS.

Strong score alignment for calibrated context, but no new native answer, no direct return of old score vector to the organism, and no new source authority. HDC228 will examine a compact bound-certified score residual so held performance is not used to select sparse columns. [Preregistration and primary sources](HDC227_PREREG.md) · [Raw evidence](HDC227_RESULTS.json). 2/2 component tests pass.
