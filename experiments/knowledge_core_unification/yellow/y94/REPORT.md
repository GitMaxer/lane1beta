# Y94: dual bound for native constrained trust search
Y77 maximizes x·z with ||z||<=R and old-source slabs l<=Qz<=h,
using bounded projected search. Write upper/lower slab inequalities
as Az<=b. For any multipliers lambda>=0, feasible z:
 x·z <= lambda·b + R ||x-A^T lambda||.
Signed Dykstra slab correction p after projecting s*x supplies
upper max(p/s,0) and lower max(-p/s,0) multipliers; infinite
bounds excluded. Any finite nonnegative multipliers give a
valid *mathematical* bound even when projection approximate.
Track best feasible primal dot and smallest dual upper, stop
bounded search at relative gap<=1e-4. Use conservative floating
allowance; not a formal exact-rounding/physiology certificate.

Actual same Y54 full native W, 18 historical candidate ONSET
effects,216 protected positive source trial rows. Independent
actual FP32 original SGD on W clones and full vocabulary scans.
Ordinary Y77 trust 360 projection evaluations, own margin gain
10.9729064; dual stopped181 evaluations (-49.7%) and gain
10.9724045 (difference .000502, <.005% relative), both zero
old floor drops/crossings. All18 meet numerical objective gap,
maximum relative gap8.041e-5, no solver fallback.
This is isolated solver-work reduction, not whole native speed
or improvement in semantic acquisition. Four tests analytic box,
no constraints, no motion and random feasible primal samples.
Do not alter active Y78/Y86 protocol; consider prospective
solver substitution under identical actual proof.
