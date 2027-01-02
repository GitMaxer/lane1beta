# G75 — joint convex triangle-cell geometry, useful but expensive
Verified normalized nonnegative combinations of mixed affine/ball
violations over exact current admissible local triangular cells.
Projection only proposes a tangent evaluation point, per-cell
triangle vertex minimum certifies all completions. Strong separate
family linear LP and pure-ball dual precede mixed dual, charge
all solver calls. No point, fact or execution returned.

Fresh 480 MHEALTH actual-window data, 864 held candidates at each
budget, six actor-disjoint folds, same triangle code across arms.

| Budget | independent outside | separate outside | joint outside | cumulative CPU independent→joint |
|---:|---:|---:|---:|---:|
|26 bits|538|556|601|.87→22.14s|
|54 bits|724|724|739|1.02→8.77s|

+60 strict exclusions relative to strong separate family, zero
false strict decisions; no inside cases. Joint 944/420 calls vs
separate636/280. High cost, no default; optional on unresolved,
high-value low-precision intersections. Separate component experiment,
no HKB reads, source truth, graph search or native benefit.
