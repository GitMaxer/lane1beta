# Y362 — fused exact / guarded QR repair geometry
Actual three Y333 independently acquired physical source histories (32 rows per owner, no new ticks): direct double SVD vs fused identical SVD bitwise across 786,432 intermediate FP64 coordinates. Guarded incremental QR full-row-rank solution uses Q Rinv^T residual; all 93 prior-history QR steps, same repair counts, max operator difference 1.5682e-14, all finite old-error and dose certificates. Small actual 32-row complete-step timing mixed: fused .83–1.13×, QR 1.01–1.81×, no strong actual performance claim. Rank-deficient, duplicate or untrusted QR uses exact fused path (not an approximate replacement).
Generated controls (complete acquisition loop):
| width×fields / rows | fused/direct | QR/direct | QR max diff | exact fallback |
|---|---:|---:|---:|---:|
|64×8 /24, duplicate/inconsistent/nearly-dependent|1.98×|1.38×|6.66e-16|17|
|256×32 /64|1.34×|3.82×|2.66e-15|0|
|256×32 /128|1.45×|5.29×|6.88e-15|0|
|512×32 /128|1.72×|6.76×|2.89e-15|0|

Fused bitwise exact across all 3,682,304 generated intermediate coordinates; all four generated cases kept repair counts and actual finite certificates. QR is numerical equivalent, not bitwise; no native acceleration claim. Explicit rank-deficient fallback unit check passed. [Actual](actual.json), [Generated scale](scale.json). No live promotion before prospective Y361.
