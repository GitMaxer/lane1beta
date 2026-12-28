# CAM LXXVIII: native RMS effective local margin step

## Hypothesis and implementation
Native SGD local margin gain (LVII) uses the rank-one geometry of the actual projector update, not optimizer-independent Euclidean step size. The native RMSProp state is per output column: $r'_j=\rho r_j+(1-\rho)(\|x\|^2/d)e_j^2$, effective error $u_j=e_j/(\sqrt{r'_j}+\epsilon)$. An actual write $W'=W+\alpha xu^T$ shifts its own logits by $\alpha\|x\|^2u$. For the two adaptive controls choose at most $2\alpha_{native}$ and $0.25/(\|x\|^2\|u\|_\infty)$; the margin control also stops at the smallest alpha meeting target-versus-competitor margin .25 when feasible. Rounded actual FP32 candidate checked for nonincreasing current CE (1e-6 allowance) and max own-logit movement .250001, with finite bounded backtracking. The optimizer EMA updates using the actual CE even when the margin scalar is zero. No global historical margin or total trajectory guarantee.

Four disposable native training controls on identical restored per-seed old checkpoint and physical new-work schedule: native SGD, native RMS (same nominal gain), normalized RMS, margin RMS. Existing actual native CE, optimizer owner, clock, and weight-write helper are used; non-scope path returns to existing native code. These are CPU FP32 experiments, not G3. [Wilson et al.](https://arxiv.org/abs/1705.08292) caution that adaptive training improvement does not imply test generalization; [Han et al., UAI 2023](https://proceedings.mlr.press/v216/han23a.html) adapt previous/current task steps, a different CL method. [De Haan et al., ICML 2026](https://proceedings.mlr.press/v306/de-haan26a.html) learn through competing preservation/control dynamics and prior curvature; this is not implemented by a scalar local guard.

## Actual independent audit
Three fresh seeds 701,709,719; common old training 488 actual ticks and 1,344 matched new training ticks (336 per arm), plus 3,196 actual arm evaluation ticks (290 common baseline evaluation ticks). Actual native event availability can differ despite physical schedules: report unconditional results and eventful denominator separately. Independent audit reconstructs exact current CE, per-column EMA, effective direction, scalar and rounded W; all 352 real source-bound readout events audited. Actual owner restore verified.

| arm | native write events | nonzero rounded writes | max actual own-logit movement | post-write target margin ≥.249999 | conditional old / new / fresh | eventful old / new / fresh | free correct old / new / fresh |
|---|---:|---:|---:|---:|---|---|---|
| SGD |92|92|0.822743|50|26/20/26|64/45/58|0/0/0|
| RMS |88|85|93.341270|84|27/21/25|64/45/58|2/2/1|
| RMS normalized |86|86|0.250001|33|24/18/24|72/51/66|0/0/0|
| RMS margin |86|56|0.250000|36|25/18/25|64/45/58|1/0/1|

Unconditional conditional denominators old/new/fresh 72/51/66, free cases 24/18/24 per arm, no both-correct free case in any arm. Sum gain 18.978/18.174/.11779/.04287. Training CE sums before→after 196.79→140.81 / 3223.84→28.88 / 192.59→170.82 / 189.26→174.11 across differing actual events; not a common heldout loss comparison. Native RMS has extreme own-logit displacement and very large pre-update loss despite strong immediate correction. Guard reduces nonzero RMS writes 85→56 (−34.1%) and limits own-logit movement, but does not improve live aggregate correctness vs SGD/RMS. Normalized RMS increases event availability with worse unconditional correctness. No adaptive optimizer promotion; keep scope off. This is a local stability diagnostic, not proof of previous-knowledge retention, global convergence, or safe GPU deployment.

Source pin c8b270203545f05aaf578ff874594d0e0e94a5ad904e5162503ddab62473fcf5. [Raw native receipts](cam_phase78_native_rms_margin_2026-12-28.json.gz) SHA a6bb9d34dbf6d0480eeaada813abfe1031e8cbe12c009fad9cef4e6d8009e16f; [independent audit](cam_phase78_native_rms_margin_audit_2026-12-28.json) SHA af36ee9681f4505a526e4603fc59836402b52ed85009fec9ca7c211712f4f957.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,413 passed, 8 skipped, 15 subtests (410.41 s); separate NightLab/native generation: 1,007 passed (87.84 s). Not additive.
