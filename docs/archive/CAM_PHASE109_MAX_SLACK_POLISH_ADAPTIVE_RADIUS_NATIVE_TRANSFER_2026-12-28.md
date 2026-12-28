# CAM CIX — warm-start max-slack polish and reserve-aware adaptive radius

## Mathematical mechanism

CIV sparse first-feasible candidate was a valid full-rival witness but had lower minimum slack than dense, causing a repeat wrong supported output on seed1153. CV bounded minimum radius at frozen feasibility only, with no transfer claim. CIX addresses both: first obtain the exact previous sparse feasible trajectory, then polish the full affine minimum slack using a feasible warm-start simplex, and qualify smaller radii at a specified fraction of reference margin. Inspired by [Jaggi, Revisiting Frank-Wolfe, ICML 2013](https://proceedings.mlr.press/v28/jaggi13.html) and constraint generation in CIII. Frozen constraints are all observed fit target-vs-rival, all original natural EOS-vs-rival margins, and every signed terminal logit drift. Dual simplex weights yield upper bound g·λ + R||ΣλA||; positive full-CPU FP64 padded and separate native-style FP32 scan gives lower witness.

Explicit `polish_rounds` (0 default) and gap tolerance. Before first feasible witness, active set and iterations are **exactly the existing default algorithm**. After first feasible, continue on actual previous feasible simplex by zero-extension for added constraints or identical warm start if active set stationary and inner budget remains. Each new rounded candidate is independently scanned globally; preserve best fully verified slack, never replace merely on active-set merit. Record exact sparse initial simplex weights equal prior final weights, first and selected witness rounds, all actual round scans, best dual upper, selected lower and measured gap, finite budgets. No global optimum or interval-arithmetic claim beyond numerical measured bound.

Adaptive policy starts from R2 polished reference on exactly the TRAIN bank. Target S = min(reference positive minimum slack, max(.005, .75 × reference slack)). Smaller radius only selected if verified full rounded witness meets S; dual upper < S−1e−5 proves below target; unresolved never moves proof lower endpoint. Bounded six trials, 1.75 initial lower candidate, widest untested bracket. All detached attempts no owner writes or native ticks. Select smallest tested verified target-feasible radius. Actual native W-only wrapper then independently solves at chosen bound and requires exact candidate digest and reserve before evaluation. No held inputs to radius, polish or training selection, no default change, no live hook.

## Native results

Exact runtime source `0969a40660c473a6c0ef5ca07c05b3553386b3ee6ca695c352f963bff52b4838`. Five reconstructed native 4×256/top2 owners, repeat1153/1181 and locked fresh1297/1301/1303. Same observed original TRAIN bank, all naturally EOS terminals, W0 independently restored for each of three arms: first feasible R2, polished R2, adaptive polished radius. 5/5 × three actual certified W-only counterfactual applications, zero native ticks/learn_batch per install, exact nonprojector state. 120 native acquired records/720 acquisition ticks. **740 actual free rollouts,7936 physical probe ticks,2728 free decoder frames**, including unique TRAIN captures and actual independent held arms. All 30 detached reserve trials audited independently; 11 target-feasible,19 target-infeasible, none unresolved (target proof distinct from simple feasibility).

| Seed | First-feasible slack | Polished R2 slack | Polished gap upper | Adaptive R | Adaptive slack |
|---:|---:|---:|---:|---:|---:|
| 1153 | .012815 | .081984 | .00000372 | 1.953125 | .064172 |
| 1181 | .012769 | .012769 | .00000401 | 2 | .012769 |
| 1297 | .017994 | .017994 | .00000398 | 2 | .017994 |
| 1301 | .026334 | .107442 | .00000376 | 1.921875 | .082078 |
| 1303 | .086485 | .158021 | .00000388 | 1.921875 | .120403 |

All three polish-improved seeds strictly improve frozen slack, other two unchanged already numerically tight. All five polished gap upper <4.02e−6; R2 polish increases first-feasible slack without changing norm/terminal guards. Adaptive 3/5 radius reduced 2.34–3.91% from2, all five verified reference-reserve targets, certified brackets width .015625. Adaptive proof is not native transfer proof; detached qualification adds ~1.63–4.95s per bank. Each actual install solver approximately .62–1.28s locally, different optimization stopping condition; no universal speedup claim.

| Same 60 held queries per learned phase-aligned arm | retries | supported known exact/30 | invalid halt/30 | unsupported invalid | recovered positive | correct recovery | physical ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| first feasible | 15 | 18 | 26 | 4 | 15 | 10 | 766 |
| polished R2 | 15 | 19 | 26 | 4 | 15 | 11 | 766 |
| adaptive | 15 | 18 | 26 | 4 | 15 | 10 | 766 |

Polished **repairs actual prior seed1153 key4/B wrong bottom-up→correct top-down** (previous CIV/CVIII regression), without changing retry admission, source support, physical ticks, or invalid outcomes. This was the exact regression isolated in CIV. All three are aggregate identical on three fresh seeds (10/18 supported,16/18 halt,7/7 exact learned retry actions and positive source). Adaptive retains 75% TRAIN reserve but loses the repeat repair (same first-feasible wrong response), demonstrating that frozen margin reserve is not a guarantee of no-regression transfer. Eligible control first/polished/adaptive supported19/20/19 out of30, respectively; all17/17 positive source. Overall two missed eligible actions, four unsupported invalid outputs. Seed1303 particularly instructive: three recovered actual positive sources still produced immediate learned EOS; all six known responses lack correct content despite positive scope, correct invalid halt6/6. More physical search is not sufficient. Next CX test fixed orthogonal epistemic-state carrier and separate actual-source residual blend; compare native content/decision transfer from same W0, no answer label in carrier. Keep no default promotion; adaptive is promising norm qualification, polished R2 strongest verified transfer so far.

## Evidence

- [Repeat raw](cam_phase109_polished_adaptive_repeat_2026-12-28.json.gz) SHA256 uncompressed `3eccd7723faa3d614f47afed88749d4ed5ee72d7aa91a8172cb9d6a51ff9714a`; [audit](cam_phase109_polished_adaptive_repeat_audit_2026-12-28.json).
- [Fresh raw](cam_phase109_polished_adaptive_fresh_2026-12-28.json.gz) SHA256 uncompressed `1dc8b23af8fe7df488dcd283ce5d356bc1f0c162df8d75da62a96cd177a15a80`; [audit](cam_phase109_polished_adaptive_fresh_audit_2026-12-28.json).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.cam_polished_adaptive_native_probe --seeds 1297 1301 1303 --out /tmp/cix.json`; `python -m tools.probes.cam_polished_adaptive_native_audit /tmp/cix.json --out /tmp/cix-audit.json`.
- G3_tested=false; release_permitted=false.

Final validation: 3,488 CPU tests passed, 8 skipped, 15 subtests; 1,006 NightLab passed; 9 focused archive/mechanism tests passed.
