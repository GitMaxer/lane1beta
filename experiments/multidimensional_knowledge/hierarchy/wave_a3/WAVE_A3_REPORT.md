# A3 — covariance-metric semantic axis reuse: real dense-gap improvement, qualified limits

Fresh seeds191/193/197 × balanced/confounded × additive/entangled, 12 actual runs, 4/4 deterministic tests, elapsed2.786s RSS40044KiB, one CPU thread. All inference is sensor-vector only; semantic axes use actual labeled training cross-statistics, no hidden factor/graph labels in selection or inference. Old/new Gram and cross-stat sufficient statistics additive. No native/source/public changes. See exact prereg and raw_waveA3.json.

## Algorithm and measured identity

For actual affine sensory design Z and label matrix Y, G=ZᵀZ+ridge, C=ZᵀY. Weighted dense ridge W*=G⁻¹C. SVD of G⁻¹/²C identifies supervised shared directions; initial rank capped12, target98% spectral energy, Euclidean orthonormalization determines stored axes. On growth keep every old axis/ID unchanged; project full objective into old span, append residual directions from G¹/²(W*−W_oldspan), same train-only target/cap12. Membership head optimized projected G and C from additive sufficient stats. Reusing the prior axes is not freezing old membership values. Matched total-rank refactor competitor recomputes all axes and therefore lacks stable identity.

Old rank12 captures .967–.990 weighted training energy. After addition 10–12 axes appended (rank22–24); original span explains ~84–86% weighted additive target fit, ~82–84% entangled. All12 old axis IDs, old basis bytes, old coordinate prefix exact. No hidden or inferred semantic name assigned to latent axes. Old rank dimensions reused by new categories without moving their address.

## High-order withheld compositions

Leaf micro-F1 / raw complete multilabel exact, average of three independent seeds per condition:

| Condition | Dense incremental | Stable reuse | Matched-rank refactor | 8-anchor protected | A1 sparse replay | A2 local |
|---|---:|---:|---:|---:|---:|---:|
| Balanced additive | 1.000/.758 | **1.000/.779** | 1.000/.792 | 1.000/.688 | .995/.500 | .716/.029 |
| Balanced entangled | .989/.367 | .977/.287 | .988/.354 | .949/.146 | .833/.058 | .534/.000 |
| Confounded additive | 1.000/.733 | **1.000/.762** | 1.000/.754 | .994/.692 | .998/.571 | .737/.029 |
| Confounded entangled | .982/.392 | .958/.271 | .977/.375 | .936/.233 | .830/.075 | .575/.000 |

Aggregate across 12: reuse leaf F1 .9839 vs dense .9929, raw exact .525 vs .5625; rank refactor .9911/.5688. Old heldout leaf .9703 vs dense .9823. This significantly closes A1/A2 gap; reusing exact coordinates incurs entangled tradeoff relative unconstrained refactor. Do not equate observed additive wins with universal superiority.

Fixed heldout feature drift (independent validation drift seed): reuse leaf .9562 vs dense .9716, raw exact .2521 vs .2219; balanced/confounded entangled reuse .920/.910 vs dense .946/.941. Selective margin cutoff calibrated on clean + distinct shifted validation, average shifted coverage .0979 reuse, dense .0719; additive shift coverage only1.7–2.9%. No robust uncertainty/posterior calibration claim; selective metrics on tiny accepted fraction must be read with coverage.

## Protection and costs

Constrained update preserves old active-label logits on eight predetermined actual old observed anchors via nullspace correction in the stable grown basis. Numerical max actual anchor error1.11e-15 across all12; not bitwise exact logits and not all old cases or new columns. Protected old confounded entangled quality .826 vs reuse .884; strong safety/learning tradeoff. Anchor equality cannot be equated to native behavioral retention or chemical stability.

Inference numeric array payload: dense31,040B; reuse/refactor/protected24,112–26,304B (22–24 axes); A1 35,136; A2 23,872–25,408. Shared graph/context metadata excluded; no full resident memory or sparse hardware claim. Training sufficient stats for dense and A3 at feature97 ×40 labels are106,312B each, separate from inference and temporary matrices. If retaining original full old head for future protection, that adds storage; this prototype measures final inference model only. High-order 80-row batch mean direct prediction dense.0146ms, reuse.0301, refactor.0275, protected.0302, A1.974, A2.837. Reuse >2× slower than dense but much faster than iterative sparse encoding; no universal speed promotion.

## Context and independent contradictions: negative

K4 train-only cosine clusters, fixed validation ambiguity cutoff, local edges trained/confirmed only from independent witness rows inside confident assigned context, all models same graph. Controlled corruption of B parent where child present refused selected formerly accepted global edge12/12 case conditions (underlying label seeds shared across sensor modes). Global residual logical false containment1/12/0 per seed persists. Context closure on strong reuse: normal high-order adds4 false/0 correct, shifted adds4 false/0 correct. Dense similarly6/0 and7/0. A2 weak model sometimes benefits because its raw estimates are poorer (9 normal correct,0 false; 5 shifted correct,2 false). Context qualification alone not enough; hold context closure. Independent witness is synthetic controlled evidence, not proof of actual causal semantics or provenance.

## Decision and next gate

A3 stable covariance axes are first promising near-dense geometry candidate: compact shared supervised factor coordinates with exact positional continuity and near-dense composition. Yet dense remains stronger on entangled and direct latency; full refactor better quality at same rank but unstable identity. Need capacity/scale stress at >1k taxonomy, nonstationarity/imbalance, explicit rank budget and true model/state memory, actual tracking of old-vs-new tradeoff and revision. No promotion or default changes.
