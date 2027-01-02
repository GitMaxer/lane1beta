# G03 — Explicit local transport composition and route disagreement

GOA may receive a sequence of already-selected chart transitions from a caller. The geometry composes `R2 R1`, `R2 t1+t2`, maintains scope/context/source pins, supports inverse and pushes oriented region inequalities forward without approximating by axis-aligned enclosures. Versions must remain current, including transport sources added to region lineage. Cross-context, nonconforming and conflicting-source composition refuse. No route finding or graph search is implemented.

For two independently supplied maps between the same local rigid chart pair, return discrepancy `||R1−R2||_2`, `||t1−t2||` and direct per-query disagreement. The former gives a bound for radius `r`: `||ΔR|| r + ||Δt||`. Nonzero discrepancy can be legitimate geometric holonomy in a curved space, so this is not a universal cycle-consistency constraint; it is an explicit **flat-local chart** diagnostic, not an HKB law validator.

Tests 4/4: order-sensitive composition, inverse, lineage, stale/revision/foreign context refusal, discrepancy sensitivity. Cumulative root G01–G03: 16/16.

## Controlled perturbation on real HAPT sensor geometry

12 panels: 4 seeds × 3 noise scales; 29 participants from the pinned HAPT archive. Deliberately rotated/transformed noisy charts of real 3D gravity descriptors, with three disjoint FIT groups (4 participants each) for A→B, B→C and A→C. Separate 7 CAL, 10 HELD participants. A fixed synthetic 0.3 radian map corruption is tested only on HELD, against a clean-group discrepancy threshold calibrated at alpha .25.

- 1,413/1,440 fault queries flagged; 120/120 held group instances detect at least one fault.
- Clean false flags 57/1,440 (3.96%); all clean queries unflagged in 97/120 group instances.
- Median mean point disagreement 0.0342 clean vs 0.3025 injected. Direct vs composed transport median measured RMSE 0.0587 vs 0.0597: no demonstrated accuracy advantage of two-hop composition.
- The diagnostic uses all three map fits; direct route fits 4 participants; composed 8. This does **not** claim equal-budget superiority over direct mapping. Per map 96 logical numeric bytes (3×3 rotation plus 3D translation), excluding metadata. No extra HKB reads, no native evidence.

This supports a bounded dispute detector for caller-provided flat local transport hypotheses. If a valid curved model requires holonomy, qualify that model separately rather than reject it here. HAPT groups recur across panels; aggregated counts are not independent subjects.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_transport -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_transport --hapt /path/to/uci-hapt.zip
```
