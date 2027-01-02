# G73 — intrinsic oriented simplex coding: strong held benefit
Successive refinement by four similar triangles, two-bit child identity:
three corners p=(q+e_i)/2 and central inverted p=(1−q)/2. Composition
retains a signed affine orientation and exact local triangular domain.
Unlike point quantization the code only says where the observed value
can lie. Linear extrema and squared-ball maxima at explicit vertices;
ball minimum certified by tangent independent of numerical projection.
Source normalized within admitted tolerance, perturbation margin covers
the original value. All 16 nested depths, boundary and 432 random
strict decisions tested.

480 actual MHEALTH windows; six fresh FIT/held actor splits, 864 held
candidate checks per arm (836 full outside/28 inside). Equal logical
coordinate budgets vs G69 distributed box control:

| Budget | Box strict | Triangle strict | CPU box→triangle |
|---:|---:|---:|---:|
|27 (triangle uses 26)|382|539|1.49→0.89s|
|54|633|743|1.47→0.96s|
|108|782|829 (14 inside)|1.48→1.08s|
|216|852|863 (28 inside)|1.45→1.63s|

54 bits +110/864 strict decisions (+12.7pp), 1.53× lower measured
local CPU; 108 bits +47, 216 near full oracle. Zero false strict
decisions across 6,912 checks, no point reconstruction, no HKB/native
authority. High precision modestly slower. This is a geometric
quantization and exact bound benefit, not a rate-distortion optimality
claim, semantic or actual transport result. Prepare source-current
canonical wire next.
