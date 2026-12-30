# Y212 incremental revision-bound source certificate norm envelope
Y211 pre-write margin rounding certificate recomputes column norms of
full W; expensive for every live awake update. Track conservative
per-column norm upper bound U_j under the original local rank-one
FP32 arithmetic model: U'_j >= (1+eps32)U_j + (1+gamma4)|g e_j| ||z||
+ underflow cushion. Initialize from actual pre-rehearsal full W, update
only after observed exact original write; no change for eventless.
Full recomputation only for qualification (actual W chain, every
column bound checked) or future stale/revision/unknown update reset.
At each recorded ONSET test candidate scalar/Pareto proof from tracked
bound, compare to Y211 exact norm certificate and actual clone. Source
Q norms recomputed from actual acquired probes. No authority grant,
hidden execution or universal numerical guarantee. Measure isolated
norm maintenance and overhead/looseness; not native live speed.
