# P21: exact bounded SVD basis memoization
P19 active canonical read anchors only change at committed waves and
teacher-specific selection/revocation. Repeated SVD on identical
ordered active subsets is avoidable. Cache only the FP64 orthogonal
basis, never W, logits, fact authority or inference. Bounded LRU 8,
exact identity/version and shape plus cloned content equality
(including non-versioned external mutation); recompute if mismatch,
no stale source subset. Cached method must return byte-exact
candidate direction and identical scalar metadata versus original
direction on every matched native writer call. Alternate execution
order for measured geometry-only timing; no whole-runtime speed
claim from doing both. Compare actual complete native hard/context
A72 on fixed seed2963 with P19 reference all stages. Numerical
benchmark separate from qualification. No runtime/default activation.
