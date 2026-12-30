# A2 measured local geometry growth and independent containment support

A1 immutable; exact fresh seeds137/149/173 × additive/entangled × balanced/confounded =12 runs. All 4 deterministic tests pass; actual one thread wall1.455s including execution setup, peakRSS42232KiB. All model and graph choices fixed before test; raw_waveA2.json includes per-case-condition witness receipts and metrics.

## Stable local append — actual result

Adaptive prediction-free dictionary choice takes smallest of4/6/8/12 residual axes reaching ≥.22 old-only new-val residual reduction. All12 chose4; actual reductions for k4 .242–.569, selected from validation only. Old code prefix/axis IDs/dictionary bytes exact12/12, old head unchanged (same object)12/12. Out of576 old heldout rows,493 have all-zero suffix and byte-identical old raw scores; remaining83 may change, maximum actual old score change .64644. Fixed old threshold preserves raw decisions for exact score rows. Learned hierarchy closure can still alter final labels; no final behavior guarantee. No old training rows used for suffix fit. Candidate readout only stores sparse per-label top indices/weights and local suffix correction, although the encoder uses dense iterative arithmetic.

High-order withheld composition leaf micro-F1 (three seeds averaged):

| Condition | Frozen | Local sparse | Matched random suffix | Fixed 12 append+full replay | Dense incremental |
|---|---:|---:|---:|---:|---:|
| Balanced additive | .239 | .708 | .650 | .999 | **1.000** |
| Balanced entangled | .174 | .530 | .304 | .827 | **.981** |
| Confounded additive | .212 | .707 | .652 | .994 | **1.000** |
| Confounded entangled | .177 | .536 | .310 | .832 | **.972** |

Old leaf score near frozen: local balanced additive .991→.993, entangled .843→.844; confounded additive .994→.993, entangled .752→.751. This is measured retention of previous *quality*, not proof semantic invariant. Full-label high-order raw exact averaged across all12: local .0104 (1%), random .0031, fixed replay .3135, dense .5854. New-test additive random suffix can match learned local, another limitation. Learning useful decomposition at local budget but not general compositional mastery.

Numeric inference payload lower bound: old sparse18,560 bytes, local append23,872, fixed replay35,136, dense31,040. Local high-order batch mean prediction .804ms, fixed replay .960, dense .0155. No speed win. Dense incremental sufficient stats (old gram/cross + new gram/cross) coefficient max error4.072e-13 vs full replay across all12; strong replay-free competitor. Its resident update stats are larger than inference payload; comparison table is inference payload only, not peak memory or sparsity. Local observed label correction under fixed suffix uses cross-stat update and reselects support; support indices exact12/12, coefficient max2.22e-16, cross max1.42e-14, old head unchanged. No general axis unlearning.

## Independent observation corroboration

Synthetic confounded train split forces leaf0→leaf6 though no such true world implication. Both fixed witness groups include disjoint independent observed contrary combinations; no final test or hidden graph used for selection. All6 confounded runs learn the false raw containment and all6 refuse its admission after independent corroboration. Sensor modes reuse the same underlying label evidence, so only three independent seed worlds per condition; do not treat duplicated runs as independent statistical support. Learnt raw edges require support and zero training contradiction; confirm only if both groups each have ≥4 child events and zero contradictions. All models share same confirmed graph.

Exhaustive post-fit underlying 1296-combination truth audit by seed:
- Balanced raw logical-invalid edges8/28/0 → confirmed8/7/0.
- Confounded raw11/31/3 → confirmed8/7/0.
Across six independent label worlds, actual false81→30. Still false due finite support despite both groups; no causal parent/semantic certification. These are true logical violations over the synthetic world (not merely extra relative to generating DAG). No inferred-edge claim for unobserved scopes or real-world independent evidence. Witness evidence is a supervised observational control, not hidden label leakage at inference, and could itself be coherently biased.

## Decision and next gate

A2 demonstrates exact stable coordinate prefix and replay-free localized membership changes at smaller inference payload, plus benefits of independent contradiction evidence. Strong dense controls dominate quality and prediction latency, and 30 false independent-world relation hypotheses remain. Do not promote. Next capacity/growth wave should test a *factor-aware local credit pathway* with sparse activation-specific output statistics and adaptive independent axes rather than globally fitting all label residuals, plus uncertainty-aware containment probability/abstention evaluated on genuinely disjoint interventional cohorts. Report actual work/memory scaling and context-specific edges; no hidden factor labels supplied at inference. No native/source/public changes.
