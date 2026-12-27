# Round 13 — equal-budget native response sampling and acquisition cost

Exact source baseline 24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee. CPU PyTorch2.6.0; offline research on actual disposable tiny Flat, not default G3, not an external trainer change or training launch.

## Fixed design, no heldout selection

Reuse the Round 05 actual 3×128 Cortex + IntegratedOrganism + recurrent Mesh + native Coincidence SLL fixture (seed19), 32 untrained token columns, common sensory afferents to both explicitly route-locked active zones [0,1]. Existing positive contacts0/1 within each Mesh source row exchange equal mass. Two disjoint zone maps define a two-coordinate plane. Positive support and physical row sum remain unchanged **exactly** on all 36 unique queries; maximum materialized combined weight-L2 radius2.0000001344. No changes to anatomy, destination indices or afferent paths. Fit signed finite response; not an infinitesimal gradient.

At training radius .5 in relative row-redistribution coordinates, compare:
- axial e0/e1, four signed measurements;
- Hadamard (1,1)/sqrt2, (1,-1)/sqrt2, four signed measurements.

Both are orthonormal, same count/radius, condition1. Interleave layouts in a predeclared schedule. Center and repeated center shared. Heldout plane directions (0.6,0.8), (-0.8,0.6), both signs and radii .25/.5, fixed before seeing native responses. That is eight withheld native measurements. Per layout train queries4, shared center2, heldout8; joint experiment costs **18 queries**, not 28 (the center and validation bank are shared). Independent deployment without shared observations would require 14 per layout including repeat. Fit J using the two materialized signed coordinate difference rows and actual response differences (rank2), center as intercept. Validation influences neither fit nor direction choice.

Two separately pinned exact state anchors at identical seed but controlled physical parameters: less-saturated c_m=2/FF=.05, fixed six physical ticks per query; saturated c_m=.1/FF=2, fixed three ticks. One logical input window. Heldout *directions* on the same anchor/input, **not heldout semantic families or unseen organisms**. All responses are observed, none interpolated or silently discarded.

Each query restores original full owner state beforehand and in finally; strict raw SHA verifies both boundaries, actual native source/afferent validation and exact decoder score receipt, frozen Mesh map hash, actual physical clock IDs, raw response SHA, complete end-state SHA. Repeated center's entire raw response and end-state digest exactly match. Total final datasets 36 queries, 162 actual physical ticks, 72 restores and 72 before/after anchor hash checks, 36 end-state receipts, all exact rollback. A deliberately injected physical-validation exception is also covered by a real same-owner restore test.

## Heldout results

Relative Frobenius error = ||predicted response minus native response|| / ||native response relative to center||, all positions/dimensions per field; lower better. Raw RMSE and per-query errors in JSON. No-response baseline relative error1.0; both fitted layouts capture some local signal, neither eliminates nonlinear observation residuals.

| Fixture | Field | Axial | Hadamard |
|---|---|---:|---:|
| Less-saturated, 108 ticks | physical Mesh activity | .17546 | .16079 |
| | native decoder input | .18855 | .17477 |
| | raw native scores | .22022 | .20534 |
| Saturated, 54 ticks | physical Mesh activity | .28676 | .28116 |
| | native decoder input | .26353 | .25712 |
| | raw native scores | .25133 | .24560 |

Smaller Hadamard errors at same query budget (6–8% relative in less-saturated, ~2% saturated) are limited to these two fixed anchor/input studies. **Negative result:** on the less-saturated radius .25 subset, raw score relative error is *worse* with Hadamard (.15763 vs .14778 axial); radius .5 gives .21616 vs .23563. Nonlinearity remains (both layouts have nonzero even residuals; measured fields rank2 above explicit 10^-8 reporting floor, not organism Jacobian capacity). All 36 eventful, no changed spike cells relative to center; actual final winner-source changes up to11 less-saturated and15 saturated. This demonstrates finite Mesh attribution changes with unchanged cortical raster, not proof of language generation improvement, universal orthogonal layout superiority, or lower training compute at G3 scale.

## Actual sample cost (final proof runs)

Times seconds, actual CPU one thread, variable shared host. Capturing includes physical forward, native score and tensor receipts. Physical-validation audit independent of capture. Before/after restore and exact anchor hashes separately measured; end-state digest is additional evidence cost, not fit. Setup includes fixture + initial anchor export/hash. The two final JSON files hold per-query raw stage timing, layout/heldout group sums, response/anchor/end-state receipts and all flags.

| Cost | Less-saturated | Saturated |
|---|---:|---:|
| Setup fixture | .886 | .255 |
| Initial anchor export/hash | .253 | .148 |
| Native capture | 7.976 | 3.949 |
| Restore before + after | 3.822 | 3.966 |
| Anchor SHA checks | 2.669 | 2.340 |
| End-state digest | 1.574 | 2.065 |
| Physical destination validation | .104 | .162 |
| Other timed query stages (intervention/maps/response digest) | .053 | .036 |
| Both fits + heldout scoring | .0152 | .0071 |
| Whole study wall | 17.599 | 13.053 |

Restores, before/after checks and end-state receipts jointly use ~49.8% / ~66.9% of measured query-stage wall. Fitting is negligible (<.1% whole-study wall). Fewer physical ticks cannot remove fixed rollback/hash overhead, and a different two-direction layout does not reduce required native queries. Earlier repeated timings differed substantially, e.g. first less-saturated capture3.112s with restore/hash3.28s. **Do not infer acceleration by comparing layout wall times on this shared host**, or extrapolate these small costs to G3/T4. Proof reruns produced identical raw physical response hashes in both anchors (36/36 across reruns), confirming deterministic geometry despite timing variation.

## Interpretation for external trainer research

Keep actual same-anchor query/rollback accounting separate from optimizer iteration counters. Predeclare signed interventions, actual weight radii, matched-prefix controls and heldout joint directions. Prefer stage budgeting: first measure a small bounded set of informative native directions, freeze immutable observations, fit externally, validate on predeclared withheld native directions/families. If local residual remains large, shrink/refit the local trust region or abstain rather than spend massive corpus compute on an unvalidated twin. Here Hadamard is a promising second candidate, not an automatic selection; near-radius negative result and lack of family holdout require more work. No slot materialization, release, weight installation or scientific production policy change.

Tests: existing Round05 response and Wave36 secant calibration tests + new R13 tests **24 passed in33.44s** on initial full-wall version; final added complete end-state parity receipt, dedicated R13 suite **3 passed in22.48s**. Includes independent exact synthetic linear solver with heldout isolation, real bounded query accounting, failure-path rollback.

Run:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round13_query_cost.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round13_query_cost.py --quick
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night13_query_cost.py tests/test_nightlab_round05_response.py tests/test_wave36_response_secants.py --tb=short
```

E=4 I=3 C=2 R=0, score **12** (2E+2I−C−2R). Strong controlled exact-anchor numerical evidence, but only two tiny physical regimes and one input. No production, official trainer, main, checkpoint, GPU, push or inference changes.
