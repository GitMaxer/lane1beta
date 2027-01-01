# BLUE — source-supported partial isometry diagnostic

The actual response chart cannot be qualified at full width32 complex
(NATIVE_CHART_REPORT). A possible weaker claim would be a reversible
operator on a witnessed low-rank subspace, without inventing behavior
in unsupported dimensions. `PartialOperator` fits an orthonormal shared
basis from centered observed X/Y FIT only. Orthogonal Procrustes on r
coordinates, identity residual on complement; means handled explicitly.
Affine isometry preserves centered distances and supports inverse;
translation does not preserve raw origin Gram. A separate ridge partial
linear operator is not inverse-qualified. Unsupported dimensions are
not claimed learned. Synthetic exact inverse and nonisometry refusal
contracts pass 2/2.

Exploratory offline analysis of the already inspected real native chart
receipts 13217/13219, 0 additional ticks. Same source-disjoint FIT/CAL/HELD
48/32/32. Two actual output representations (projected Mesh64, native
L5 64D), three independently observed transformed-input responses
A/B/C per owner. CAL chooses rank r∈{1,2,4,8,12,16,24,32} and ridge lambda,
requires ≥5% gain over best no-learned-transform baseline and dense
ridge CAL; isometry additionally requires real centered Gram distortion
≤.15. Strong identity, target mean, source-target mean shift and dense
ridge. No correct token or natural language label enters.

**0/12** isometric candidates qualify (11 centered Gram refusals, one
gain refusal). **0/12** partial nonisometric candidates qualify (10
gain refusals, two stronger dense control refusals). For HELD diagnostic
Mesh transitions, best reference relative error .463–.585, partial
isometry .491–.582, partial linear .508–.609. L5 isometry can be severely
worse (seed13219 B 2.724 vs reference .291); source-variation norm is
tiny, so matching raw common mode is not meaningful. Some individual
unqualified partial variants happen to be better on HELD, but CAL
failed, and prior HELD inspection motivated this hypothesis; do NOT
treat them as qualified or cherry-pick.

Thus simply shrinking the learned operator chart to physical rank does
not solve the measured native nonisometry. Do not enable partial chart
on native output. Focus future causal work on timing/availability,
downstream effective metric and feedback of actual measured outcomes.
Detached synthetic operator geometry may still be useful as an
independent HKB representation, not a reconstruction of actual physiology.

Reproduce with chart typed receipts (see NATIVE_CHART_REPORT):
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_partial_chart
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_partial_chart \
 native_chart_evidence_13217_packed.json.xz native_chart_evidence_13219_packed.json.xz \
 --out partial_chart_evidence.json
```
