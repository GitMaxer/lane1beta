# Y178 portable source-only scalar calibration full pipeline
Y176 combines safe packed-only storage + CPU score lease but
still takes already observed source correction. Native Y143
successful scalar alpha grid is source-only prior/current
same-row feature delta, not Y145 detached joint coefficients.
Implement exact tiled affine margins using two W multiplications
per block instead of four; conservative near-tie/direct
fallback and original np.argmax first-grid tie rule. Require
typed current source Binding digest and actual FP32 paired
observations, unique source/row, full W, source targets only.
Choose smallest original global CPU source certificate codec
(Y161) and exact signed-zero elision; storage cannot grant
authority. Do not retain correction vector in resulting bank.
Actual independent Y143 archives72 sources, compare native
calibration margins/alpha/delta signed bytes, exact chosen
codec/payload, Y176 actual72 wrapper scoring, full W/owner
scoped controls. Measure calibration component only on actual
same W, no whole-runtime claim. New isolated code not imported
by native default; no held-derived selection, no main/shared.
