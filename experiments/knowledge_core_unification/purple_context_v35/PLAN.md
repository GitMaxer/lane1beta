# P35: compensate local self-leverage of manifold preconditioning
P29 norm-preserving projected manifold direction (bounded .65 rad)
underperformed same-angle sham and stock. In P19 increasing
unprojected update norm was useful; angular change reduced local
self-leverage. Test exact same source-qualified train-only
covariance direction, but compensate its x·y teacher leverage:
multiply y by min(1.5, 1/cos(actual angle)); stock if no support.
At cap .65 this restores x·y/||x||²≈1 with norm≤1.5. Compare
true compensated vs unrotated x with same *own-state* norm
dose, as well as previous uncompensated P29 and stock. Same actual
onset-only transform, original native error/gain and W callsite,
no STOP or source/forward change. Fixed seed2963 first, no held
fitting or norm equality across divergent trajectories claimed;
independent 2971 if time/positive. No release/main/GPU.
