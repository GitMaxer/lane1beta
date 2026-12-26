# Wave33 — language and observational integrity

Base: 2f5e76a25d0b5820d60088ec9c6dff0ae8742549. CPU-only regression and mathematical diagnostics; no G3/GPU, checkpoint modification, new learning rule, decoder token ban, or native free-generation claim.

## Verified corrections

- Evaluation patch planning cached a class plan by inspecting an instance attribute. An instance mock could make the plan infer a nonexistent learn kwarg on IntegratedOrganism._update_limbic and contaminate subsequent instances. Class descriptor binding is now separate from instance override inspection. Explicit instance learning gates are closed without changing the class cache; incompatible overrides of actual learning gates fail closed. Ordered actual integrated CPU tick/evaluation tests verify exact serialized SHA restoration, including injected failures. The new manually assembled fixture initializes its required neuromodulation reference; native state initialization is not changed.
- Representation-ceiling geometry now uses captured, observed post-role features passed through decoder_input at decoder dtype; the reconstructed features remain a validation constraint rather than being substituted for the observations. Reconstruction tolerance is not equality. Canonical and alternative answer metadata is checked, and the anchored current-state digest is verified again after the diagnostic. Pair collision status is exact element identity, not a floating-point norm rounded to zero. Extreme finite norms are rescaled; ordinary FP64 norm behavior is preserved. Unrepresentable values fail closed.
- EOS evaluation metrics no longer silently cast FP64 diagnostics to FP32. Chunked normalization uses a running centered log partition, avoiding cancellation when finite logits have large common offsets. Native EOS row metrics also use stable centered normalization. Winner ordering and native generation remain unchanged; ordinary metric last bits can differ. These changes do not assert equivalence of teacher-forced and production free-generation paths.

## New offline ideal two-label family-margin bound

For fixed native observed, eventful decoder vectors x_i and exactly two unambiguous labels, define z_i = s_i x_i with sign +1 or -1 according to label. Assuming only the ideal relaxation that each decoder column has norm <= R, d = w_y - w_z satisfies ||d|| <= 2R. Simplex minimax gives

max_{||d||<=2R} min_i z_i^T d = 2R dist(0, conv{z_i}).

For any feasible simplex witness alpha, q = sum_i alpha_i z_i supplies an upper bound 2R ||q||. Choosing d = 2R q/||q|| when q is nonzero and independently rescoring every row yields a lower bound (at least zero by using d=0 instead). The standalone role_family_margin_hull probe uses bounded, normalized Frank-Wolfe iterations with explicit simplex-witness reconstruction and numerical guards. This is a fixed-feature, ideal two-column-ball relaxation; a numerical witness is not an interval-arithmetic certificate. Nonseparability in the relaxation rules out the requested positive margin for the fixed observations, but separability does not imply actual capped/materialized all-vocabulary intervention feasibility, held-out recovery, or retention.

Synthetic example: label y vectors +/-e1 and label z vectors +/-e2. Every cross-label distance equals sqrt(2), so individual pair bounds look permissive, yet the signed convex hull contains zero and the common achievable margin is zero. Separable control: y=[(1,0),(1,1)], z=[(-1,0),(-1,-1)] has ideal worst margin 2 at R=1. These demonstrate why pair checks are insufficient before further decoder-only optimization. Use actual native observations, answer-class adjudication, immutable same-organism receipt identity, and separate held-out trajectory checks in a future experimental run.

Primary algorithm reference: Martin Jaggi, Revisiting Frank-Wolfe: Projection-Free Sparse Convex Optimization, ICML 2013, https://proceedings.mlr.press/v28/jaggi13.html .

## Verification scope

11 focused Wave33 CPU tests passed; the ordered cache-poison regression plus three preceding v20 evaluation cases passed 4/4. The exact ordinary paired-margin FP64 parity regression and focused norm test passed 2/2 after the final norm implementation. These CPU fixtures establish the stated software and algebraic properties, not native G3 language-generation quality. Exact teacher-forced/free-prefix trajectory equivalence remains a separate experiment.
