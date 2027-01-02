# G71 — progressive query-conditioned precision reading
Go beyond fixed G69 allocations: after a uniform 1-bit-per-scalar
initial read, request three facet-bit refinements per round. Selector
receives only current closed intervals, explicit known anchors and
current strict geometry; never untouched coordinates. Active unresolved
linear/ball constraint widths drive next refinement. Compare same
budget trajectory (27/54/108 bits for 9 facets), same round size and
early stop: uniform balanced, static anchor importance decaying with
precision, candidate-conditioned active geometry. Strict cert can stop
all further reads. No inference from unresolved state. Real MHEALTH
six fresh actor-disjoint seeds 24301,24311,24319,24323,24329,24337;
omit activity 2/4/5/7/9/10, 4 trials per held actor, 12 candidates/trial.
Full descriptor oracle, source callback implements a simulated exact
quantized sensor observation. Count useful strict decisions, actual
logical bits, callback and geometry calls, CPU, per seed. No HKB reads
or bytes claimed from simulated callback; native and fact authority
excluded. Verify no rollback/non-nested prefix, cap, early stop and
same-prefix selection invariance under changes to unrevealed bits.
