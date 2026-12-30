# Y211 pre-write numerical floor certificate for adaptive waking credit
Y208/Y209 cloned whole native W for exact local FP32 checks, impractical
before every future live update. Derive conservative CPU IEEE FP32 rank-
one update model for actual W + g*z*e^T with original torch outer/add_
arithmetic. Bound represented entry error by eps32*|W_ij| +
gamma4*|g z_i e_j| + conservative underflow term (eps32 twice unit
roundoff, covers scalar conversion/product/add and possible FMA).
Per-column error norm from actual W column norms, z norm and e; source
margin target-rival error via Cauchy-Schwarz, with FP64 score arithmetic
buffer. Explicit finite/overflow guard; no CUDA/TF32 guarantee.
Test actual same-state scalar and Pareto clone directions on four
qualified original W trajectories, all46 scored ONSET states, compare
all original rival discrepancy to bound, source floor admission
exactness vs actual clone. A strict .01 floor and prior native rounded
3e-5 tolerance separately; preserve strictly positive recovered source.
No false-positive admission tolerated. This is a conservative conditional
numerical model, not semantic guarantee or live mutation. No new
native path, don't touch already-running Y195.
