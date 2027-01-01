# Y97: explicit local old-margin debt budget, prospective forecast

Y72's verified full-floor protected native arms (slab 23/72,
ray 20/72) lag same slab-norm native direction (41/72); exact
same-probe stock pending. Y85 current source read alignment
improved a detached local read margin but is pending live Y86.

Motivated by Gradient-Guided Epsilon Constraint Method for
Online Continual Learning (NeurIPS 2025,
https://proceedings.neurips.cc/paper_files/paper/2025/hash/b3c2854d9e94282a373d8fa58b567b27-Abstract-Conference.html),
test explicit bounded old-source debt rather than treating
every historical margin floor as an absolute invariant.
We do not import the paper's optimizer or apply a held outcome.

For native x, feasible read-aligned z and original rank-one
gain/error (g,e), interpolate v(t)=(1-t)z+t x. Original norm
bound follows by convexity. For currently positive other-source
read margins m_i(t), floor f_i=min(m_i(before),.05), define
D(t)=sum max(0,f_i-m_i(t)). Since each m_i is a minimum of
affine target-rival differences, D is convex and nondecreasing
from its feasible near-zero endpoint. Fixed budget fractions
0,.25,.5,1 of native debt give the furthest direction toward
native along that segment; no arbitrary dose amplification.
Nonzero budget intentionally permits current margin deterioration
and crossings; never a safety or retention certificate.
Exclusive to detached actual W clones, same already-recovered
36 current source probes and 18 native historical source updates
as Y85, independent FP32 native writer + full 50,257 rivals.
Measure debt, crossings, read and teacher margin gains, native
alignment, original norm. No live arm until evidence, and no
parameter retuning of already running cohorts.
