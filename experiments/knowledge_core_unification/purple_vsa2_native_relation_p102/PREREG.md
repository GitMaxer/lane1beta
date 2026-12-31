# P102 preregistration — actual recorded source geometry, no new native run

The previous P89 raw receipts contain exact float32 vectors at stimulus, raw
query and selected query stages for 75 actual physical prompt replays. Use
only the first 72 matched prompts (4 unordered actor pairs, two direction
orders, three query modes, three paraphrase templates). Last three
unsupported controls are described separately and not used for learning.
Do not use produced tokens, scores, target badges or expected language
answers as features/training inputs. The source-stage arrays are verified
against their recorded SHA256, shape, dtype, case, prompt IDs and owner.

Two paired operations: swap actor order while keeping query mode/template
(9 pairs per group), or swap before/after query while retaining the event
direction/template (6 pairs/group). Each case pair is evaluated both ways.
Four fixed group-disjoint folds: test group i, validation group (i+1)%4,
fit remaining two. Groups are unseen combinations of actors; individual
actors may recur, so this is not novel-entity or independent-corpus proof.

Normalize each source vector separately; reject zero vectors. Compare
identity, mean translation (orientation-aware control), ridge residual
operator and orthogonal Procrustes (fixed regularization), and an affine
involution (reflection about learned low-rank antisymmetric subspace).
Rank choices (1,2,4,8) and ridge penalties (0.01,0.1,1) selected using
validation only. No target identity given at inference. Each method
evaluated for squared-L2 and target retrieval among all 18 same-group
prompts including source (ties within 1e-8 separately refused). Shuffled
pair controls rerun fitting/validation after permuting pairing inside each
group, frozen before the untouched true test. Report per-fold results,
not a statistically independent 144-sample assertion.

This is an exposed historical single-seed replay: an error localization and
engineering screen only, not a native runtime intervention or fresh semantic
qualification. A candidate advances only if it improves held identity
baseline in every fold, not merely mean metric, and beats its shuffled
counterpart and strong flat controls. No default changes. Publish aggregate
metrics and reproducible code, not raw receipts or tensors.

## Exploratory follow-up after the first screen (not pre-registered)

The order reflection worsened identity errors, role reflection improved them
but lost to flat ridge. Test the midpoint-protecting eigenspace
`dd^T - 4 centered_midpoint centered_midpoint^T` (see contrast.py).
This is an exact symmetric pair error objective for affine orthogonal
involutions. Candidate ranks 0,1,2,4,8 validation only; positive eigenvalues
only. Apply the same folds/controls. This follow-up reuses the already exposed
panel and cannot qualify itself for native deployment.
