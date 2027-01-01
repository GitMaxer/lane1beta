# Y219 — skip unnecessary optimization at the full native radius

**Detached conditional pre-write proposal, not live learning.** The
baseline scalar direction is already the analytic maximum of x·z on
the actual ball ||z|| ≤ ||x|| when alpha=1. The original safe scalar
numeric certificate is still mandatory. In this case the shortcut uses
the original x, instead of permitting a tiny candidate gain from the
reference's floating point norm slack. Constrained cases take the
unchanged direct Y214 solver.

Matched alternating-order comparison of 46 actual archived ONSET
states from four independently qualified original native trajectories:
- 33 full-radius cases, all 33 proposed clone W hashes identical to
  actual scalar clones; 13 constrained cases, all 13 hashes identical
  to direct Y214. Total 43/46 direct W hashes identical.
- Teacher dot 171.6895516351 → 171.6895515358; maximum individual loss
  5.38e-8, no material loss (>1e-6). Aggregate source own gain
  27.82780689 → 27.82779805. Zero source margin regressions against
  either scalar or direct at 3e-5 tolerance; both 15 noneligible
  crossings. All actual protected floors pass.
- Aggregate measured guarded proposal 12.109 → 4.813 s (2.52×,
  60.25% lower), median 248.69 → 31.71 ms (7.84×).
  Full-radius subset median 242.27 → 30.79 ms (7.87×); constrained
  subset 272.76 → 284.55 ms (measurement variation, same algorithm).
  Timing is detached guarded-proposal component only, not organism
  runtime or a language-performance result.
- 2 focused tests passed. Exact original W chains reconstructed;
  candidates independently cloned and scored against full vocabulary.
  The output field 'compact' denotes the shortcut arm in the reused
  matched archive harness.

Retain Y219 as a prospective optimization of Y214, subject to future
native qualification; do not activate or alter ongoing Y195.
