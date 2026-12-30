# Y145: separate shared drift from source-local read residual
Y141 two actual owners: row-local delta gives smallest geometric and
target-margin error but fitted ridge also predicts 72/72 winners.
Y142 source-calibrated inverse first-token 37/72 versus stock33/72,
wrong same-context direction35/72. Test source specificity more
precisely before broad native integration.
Use same qualified Y108 stock native two seeds, exact reconstructed
full final W and actual pre/post source read pairs. For each learned
source i, define inverse drift d_i=x_pre−x_post. Compute unit shared
context direction u_i from mean d_j over other same-context sources,
excluding i; split physical displacement p_i=(d_i·u_i)u_i and
r_i=d_i−p_i, exactly orthogonal. No held inputs/targets in calibration.
Source-only full-vocabulary margin maximization over fixed
(alpha,beta)∈{0,.25,.5,1}², requiring gain>1e−4, minimum L2 on ties,
with p/r capped by actual d_i. Compare stock, shared-axis only,
local residual only, prior coupled α=β, jointly calibrated α/β, joint
with opposite residual, joint with deterministic wrong same-context
row residual projected into same orthogonal complement and matched
residual norm. Keep shared component exactly identical in controls.
Test current held wrapper actual read only at matching prior/current
source row; no cold prediction, no held labels for scale. Full score,
same-case recovery/loss and correct first token versus actual native
stock; no native output or EOS claim. If joint true not distinctly
better than shared-only or matched wrong residual, avoid additional
complexity. No default/main/shared.
