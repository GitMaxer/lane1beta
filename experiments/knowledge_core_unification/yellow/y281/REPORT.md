# Y281 — fixed Theta, mutable source-owned transition moments M

Y279 actual physical next-event pairs support conditional local dynamics, but adding history failed; Y280 fresh rollout is pending. Y281 addresses the *acquisition/revision mechanism*, not predictive efficacy. For each native gain role, fix an independent orthonormal rank-8 residual subspace Theta from four fit-only source entities (three gains). Use eight other fit sources for mutable M; gaincal and held sources not used for fit/basis. The observed signed target event pairs and source witnesses come from existing physical Y272 receipts, independently audited by Y279. Receipt digest binds owner, encoder, source, gain, both signed native vector hashes, winner counts and witnesses.

Store centered sufficient statistics (n, mean x, mean r, G=sum centered x outer x, C=sum centered x outer residual r) in a balanced bounded source-slot tree. For two groups, merge each covariance via stable parallel central-moment identity, adding n_a n_b/(n_a+n_b) times the product of mean differences. Source replacement/revocation changes one leaf and recomputes ancestors; no subtractive downdate or other-role changes. Each role has independent root, immutable fixed Theta and explicit source generation/receipt, with tombstones and no slot reuse for another source. Issued transition plan is immutable and bound to current live memory and root; stale or fabricated plan refused. Local regularized residual map optionally clips spectral norm to 1 in fixed subspace, leaving orthogonal complement unchanged. This is detached numerical M, not a native writer, external evidence authority, or proof of speech.

**Actual archive verification:** three fixed Y272 seed datasets; 90 source lifecycle edits (initial fit, revoke and reacquire an existing observed source under new logical revision), 180 unaffected other-role root checks, nine stale plans refused. 829,440 full-coordinate prediction comparisons against independent direct dual refit, max difference 7.34e−17. All three gain anchors per seed obey nonexpansive numerical bound. Fixed basis remains unchanged.

| Seed | Gaincal MSE candidate / identity | Held MSE candidate / identity |
|---|---:|---:|
| 21701 | 3.008e−6 / 2.844e−6 | 1.021e−5 / 9.926e−6 |
| 21703 | 5.437e−6 / 2.937e−6 | 4.082e−6 / 4.384e−6 |
| 21707 | 3.564e−6 / 3.422e−6 | 1.316e−6 / 2.230e−6 |

No predictive qualification: all independent intermediate MSE worse than identity. Existing captures reused, no new physical ticks. Strong source-local maintenance result does not imply good learned dynamics.

Separate repeated projected-shape scale fixture (synthetic identities, not new independent observations), update plus compile vs strong direct projected refit on all active rows:
| Sources | Tree update+compile | Direct rebuild | Speed ratio |
|---:|---:|---:|---:|
| 1,024 | .315 ms | .148 ms | .47× |
| 4,096 | .376 ms | .418 ms | 1.11× |
| 16,384 | .445 ms | 1.495 ms | 3.36× |
| 32,768 | .535 ms | 3.012 ms | 5.63× |

Max matrix difference 5.96e−14. Tradeoff: storing two 8×8 moments and two means at every active leaf/internal node is memory-expensive (approximately 75 MB of numeric moment arrays at 32K one-row sources, excluding Python objects; direct x/r projected arrays ~4.2 MB). Prefer direct refit for small roles and investigate page-level moment aggregation rather than promote this as universal. Path-local source generation is the main new mechanism. No native runtime acceleration or activation. [Actual and scale measurements](results.json), [implementation](moments.py), [tests](test_moments.py).
