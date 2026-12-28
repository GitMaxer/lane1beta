# CAM CV — certified required-radius interval, not a guessed credit budget

## Mathematical mechanism

CIV confirms sparse candidate installation at R=2, with fresh aggregate held parity but a repeat regression and smaller frozen minimum slack than dense. A correction always saturated at a global radius can be unnecessarily large for some banks; blindly reducing it can make the exact fit plus EOS/drift constraints infeasible. We ask a narrower question before more native experiments: what smaller radius is **provably required/sufficient** for the same actual frozen TRAIN rows?

For fixed affine margins/drift constraints and Euclidean ball `‖Δ‖_F ≤ R`, the feasible domain is monotone in R. A strictly negative numerical outward-padded sparse dual upper bound certifies infeasibility at tested R (and all smaller radii). A positive full-primal rounded FP32+FP64 witness certifies feasibility at R (and all larger radii within policy). Keep the largest certified infeasible lower endpoint L and smallest certified feasible upper endpoint U; unresolved/budget results move neither endpoint. Search midpoint of widest untested interval within the proven bracket, no use of held answers, no claim of exact interval arithmetic. At most eight detached solve attempts per bank (endpoints 1.75,2 and six further trials). True minimum feasible radius is bracketed as `R* ∈ (L,U]` conditional on these frozen observed rows and conservative numerical witness. No synthetic physical event or weight installation.

Actual data: same five historical observed native TRAIN banks of CI, 516 features,31 actual columns,32 fit/8 known terminal rows. Exact unchanged runtime SHA `68b72d2993dd8662bceeaa4e83a5cecf861fde412bef86b09368dd87ead6356f` (CIV wrapper present but never called). Same m=.15, α=.5, drift cap1.5, active256, outer8, inner2048, full-vocabulary independent block audit. No native owner writes or native training ticks. Forty actual numerical solve attempts, **22 full feasible certificates,18 strict negative dual infeasibility certificates, zero unknown in this locked cohort**, all independently audited. 206 complete scan passes including each baseline, 349,376 affine constraint visits. The selection utility rejects contradictory proof bounds and handles explicit unresolved tests.

## Results

| Actual archived bank seed | Infeasible at L | Feasible at U | Interval width | Required feasible radius cap vs R2 |
|---:|---:|---:|---:|---:|
| 1153 | 1.80078125 | 1.80468750 | .00390625 | −9.77% |
| 1181 | 1.96875000 | 1.97265625 | .00390625 | −1.37% |
| 1223 | 1.84375000 | 1.84765625 | .00390625 | −7.62% |
| 1229 | 1.76953125 | 1.77343750 | .00390625 | −11.33% |
| 1231 | 1.91015625 | 1.91406250 | .00390625 | −4.30% |

Every bank is certified **infeasible at R=1.75**; all R=2 feasible. Hence the large correction norm was not merely arbitrary solver inefficiency, and a single lower radius cannot safely be assumed across owners. Per-bank certified caps could reduce the permitted norm by approximately 1.37–11.33% while preserving the frozen guard. This proves neither better held transfer nor actual live training efficiency. The upper endpoint can sit near a fragile small positive margin. A later owner-bound experiment should lock per-bank radius qualification, choose a documented safety reserve above the certified U (never use held for radius selection), compare native held quality and worst-state errors against R2 and max-slack optimization, including current-main owner/lease requirements. Keep original dense defaults and experimental sparse mode.

## Evidence

- [Raw detached bracket attempts](cam_phase105_sparse_required_radius_2026-12-28.json.gz) SHA256 uncompressed `aa88b77b20b40cae8df6d255898775e17e6b4b203d22981fba8f0565cadb3dd7`.
- [Independent all-rival and sparse-dual bracket audit](cam_phase105_sparse_required_radius_audit_2026-12-28.json).
- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.cam_sparse_terminal_radius_probe --archive docs/archive/cam_phase101_native_retry_phase_repeat_2026-12-28.json.gz docs/archive/cam_phase101_native_retry_phase_fresh_2026-12-28.json.gz --out /tmp/cv.json --audit-out /tmp/cv.audit.json`.
- G3_tested=false; release_permitted=false; **no native owner writes** and no default runtime changes.

Validation: exact unchanged runtime from CIV passed **3472 CPU, 8 skipped, 15 subtests and 1006 NightLab**. New radius probe/independent complete archive and contradictory/unknown bound tests **3 passed** (2.06s). Compile/diff check PASS. Research branch only.

Post-publication CIII remote CI identified archive replay FP32 CPU-kernel difference (1e-7 equality threshold, not an observed violated margin). Follow-up audit-only portability correction retains exact archived dual floors and independently enforces the stricter recomputed floor for every feasible candidate; current native FP32 and FP64 full-rival checks are not weakened. Focused sparse/radius/native archive suite **9 passed** locally. Remote recheck pending.
