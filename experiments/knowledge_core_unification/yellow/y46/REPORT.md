# Y46: convex scalar local-credit utility and dose diagnostic
One-dimensional actual rank-one native projector step: scalar a∈[0,1]
multiplies represented update z e^T. No external W fit and no feature
direction change. Since each correct-vs-rival frozen margin is the
minimum of affine lines along a, negative margin is convex; softplus
is convex nondecreasing. Sum of mean old actual source loss, current
actual teacher loss and positive-margin floor hinge (lambda=4, floor=.05)
is convex. Deterministic bounded line search, endpoints checked and
maximal-alpha tie rule. If original STOP-projected z satisfies a
positive prior floor with feasible origin, any scalar in [0,1] remains
in that convex constraint set. This does not guarantee future actual
event support, native state or speech.

Actual frozen-probe diagnostic on six independently audited Y36
native archived owners. For each of 123 actually scored additional
native rank-one updates reconstruct exact CE error full vocabulary SHA,
candidate current W, frozen training source scores and observed
current teacher logits. Optimize alpha on that **actual evolving
control state** (not a counterfactual accumulated native model);
no held features, labels, or outcomes. 1001-point independent grid
certificate for every optimizer; 4 contract tests including endpoint
help/harm, interior and invalid data. No default activation.

- 43/123 updates proposed attenuation, mean alpha .7755.
- 22 zero proposed steps, all STOP; none of 70 ONSET steps zero.
- Frozen previously positive loss events: stock 134 → adaptive 67
  (50% reduction). Uniform half-dose would yield 32, so adaptive
  does NOT maximize old margin protection alone.
- Aggregate current actual teacher margin improvement stock54.491,
  adaptive49.537 (90.9% of stock), uniform half27.246. Current
  positive margins stock/adaptive both111/123. Adaptive objective
  improves over both stock and half by construction.
- STOP zeroing is a serious safety concern from previous native Y23
  and position-credit studies. Treat as detached diagnostic only;
  prioritize combined actual content/event support and learned EOS
  in any native matched check; no blanket STOP suppression.

Next: if Y43 scaling or Y40 native read localization shows residual
interference, test a constrained nonzero STOP gain floor and matched
dose native guard prospective, not selection from held. Its scalar
mechanism is distinct from Y23 changing update direction, but no
claim it solves live physiological regression.
