# G27 – preserve stable geometric overlap and explicit conditional uncertainty

G26 nearly parallel constraints were rejected rather than inventing
unobserved resolution. Optional stable truncation keeps only singular
directions s≥s_max/max_condition (above numerical rank tolerance); still
checks full-stack consistency residual. Retained subspace coordinates
remain conditional, omitted rank unknown. Strict refusal remains default.

If the caller explicitly assumes each current map's true overlap error
norm ≤ε_i, retained coordinate error obeys
||z_hat−V_r x||≤sqrt(sum ε_i²)/s_min,r (plus float64 margin). This is
a deterministic conditional assumption, not calibrated held truth or an
independent probability guarantee. CAL cannot supply universal ε.

Six new independent controlled seeds, six scenarios 432 actual HKB held
evaluations. Stable truncation recovered 72/72 previously refused nearly
parallel cases, rank2 unknown2, median error1.28e-8, bound .00500000063.
Clean complementary and parallel 144/144 preserved; all216 conditional
bounds covered when explicit ε=.005 per-map assumptions held. Redundant
and nearly parallel wrong-source shifts refused144/144. Complementary
wrong source still admitted72/72, none satisfy assumed bound, error .07071
vs bound .00707; no factual or execution authority. Clear separation of
numerical stability, declared error and source authenticity. No HKB rewrite,
graph search or native claim.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_stable_fusion
