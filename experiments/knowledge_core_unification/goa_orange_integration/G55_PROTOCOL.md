# G55 — exact incremental star terms, same source and work cap

G54 repeatedly evaluates identical common-query pair bounds while only one
actual candidate role is newly read. For a fixed fully read incumbent and
query, per-rival per-block bound can change only when that rival block
transitions unread→read during this serialized current call. Retain one
incumbent's bound terms (float64) plus actual-read mask; reset on changed
incumbent, never persist across calls, no source-frame cache beyond existing
G52 call. Keep separate memory cap (9 bytes per candidate-block), fresh-star
fallback if memory insufficient. Actual new comparisons only count against
existing cap; reserve one final certificate. Sum terms in fixed block
order. Make star facet sum row-shape-independent (explicit FP64 row sum
instead of shape-dependent BLAS dot; maximum prior difference evaluated
~1.4e−14, existing conservative 1e−8 weight margin remains).

Compare actual HKB 3 independent seeds, 8/32/64/128 candidates, both equal
role weights and strong first-role weight 8 (explicit diagnostic task,
not learned). Same high comparison budget (65,536) for bit-exact reference
vs incremental including exact frame/recipe/roles/order/candidate/proofs;
compare default 4,096 cap for read efficiency/conditional separation.
Report actual newly computed pair terms and reused terms, memory, timing,
source reads unchanged unless cap removed earlier interruption. No semantic
or source authority claim. Explicit unused-role frames remain unread.
