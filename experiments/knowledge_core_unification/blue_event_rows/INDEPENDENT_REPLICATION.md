# Blue03M independent replication — preregistration

**Status: design frozen and harness implementation added on `research/blue03m-replication-3191`; no native replication result yet.** The runner accepts `--seed` and the `assignment_swap` arm applies the reversed geometry only during training, then restores the true mapping for evaluation. This harness change is not a native result or a main/runtime change.

## Question

Does binding the same stable identity and role to separately witnessed event rows, with a geometry that preserves identity but separates the observed location, improve learned context-dependent answers on a fresh native owner?

This tests known facts and new wrappers from one fixed panel. It does not test novel facts, autonomous location parsing, or open-ended reasoning.

## Evidence motivating the test

Blue03H showed distinct actual physical inputs/features for all 24 same-identity location pairs, yet learned 0/24 complete paired outputs. Blue03M's event-scope-only arm also learned 0/24 complete pairs. Event scope plus fixed location geometry reached 45/48 exact individual answers and 7/8 held complete pairs in one seed. This suggests that event-level write/trace separation and location geometry may work together, but the result needs independent replication.

## Frozen panel and budget

- Fresh disposable CPU Flat owner, seed **3191**, same exact source pins and public assets as Blue03M.
- Preserve the exact Blue03M panel: four names, two roles, two locations, four balanced color targets absent from prompts, 32 train source events, 16 held source events, three 32-lesson training waves, and the same three negative inputs.
- Keep the lesson schedule, teacher dose, BPE checks, row capacity, train/evaluation timing, native ticks, full vocabulary, and rollback protocol identical across arms.
- Use the exact same pristine initial owner digest for all three arms. Restore the owner's weights, clock, and transient state before every scored query.
- Do not tune the seed, panel, geometry, hyperparameters, or endpoint after opening held results.

## Arms

1. **Event scope only:** distinct current event/location source receipts qualify rows; no location transform.
2. **True location geometry:** the existing fixed norm-preserving location geometry is applied from the exact observed location bytes/BPE span during both training and evaluation.
3. **Training-only assignment swap:** use the same geometry and dose, but reverse the location-to-geometry assignment during training. Restore the true source-derived assignment for evaluation. This is a deliberately mismatched binding control; swapping both train and evaluation would be a global relabel and could preserve accuracy.

The swap may alter only the geometry assignment. It must not alter source bytes, receipt validity, response targets, row capacity, lesson order, teacher exposure, native timing, or evaluation queries. All three arms must have equal source and trace availability.

## Endpoints

Primary: exact answer text **and** natural learned EOS for both locations in each held pair. Report the held single-query accuracy and complete held-pair accuracy separately. Include every denominator, including eventless or refused queries.

For each query, audit actual source receipts and location spans, selected scoped row, apical trace status, presented tensor, full-vocabulary score vector, physical ticks, output text, and owner rollback digest. Revoking the current location receipt must refuse that event-scoped row; it must not create authority from the stable identity receipt alone.

## Acceptance and interpretation

A replication signal requires at least **7/8** complete held pairs in the true-geometry arm and an improvement over both controls, with equal event and trace availability. This is a minimum signal, not a perfect-accuracy claim. Any missing, revoked, conflicting, stale, or mismatched context witness must refuse scoped authority. Publish failures as well as successes.

A pass supports this exact two-location known-fact mechanism on one independent seed. It does not qualify broader context vocabularies, a third location, independent cohort robustness, or main/runtime activation. Each requires a separate preregistered result.
