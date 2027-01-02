# R18 contractive low-rank screen: upper-bound certificate

This proof applies to the actual numeric CPU implementation and original
native source/query blocks, not to an idealized PCA model. The only role of
the source-only eigenspace is to choose a useful basis. No eigenvalue,
projected rank or nearest point is accepted as source truth. The screen
returns an upper bound on the stock FP32 cosine; only impossible candidates
are removed. Actual native FP32 source roles/pairs, exact sum order/rank and
the existing live owner/source qualification always decide results.

## 1. Certify the stored basis as a contraction

Let B be the actual stored binary32 m×D basis, treated as exact real values.
It is initially chosen from leading eigenvectors of uncentered source-only
covariance, rounded to binary32. Do **not** assume that the eigensolver or
rounding preserved exact orthonormality.

Compute Ghat = B B^T in binary64, promoting actual B entries exactly. For
each dot, the CPU arbitrary multiply/add reduction bound is

~~~
|Ghat_ij - (B B^T)_ij| <= gamma_(2D+4)(u64) ||B_i||_2 ||B_j||_2
~~~

with outward row norm products and explicit FP64 rounding allowance. A
conservative upward maximum absolute row sum of Ghat plus entrywise errors
bounds the spectral norm of real symmetric B B^T (Gershgorin/infinity norm).
Scale the rounded basis slightly downward and recompute this certificate on
the actual stored FP32 values until the bound is <=1. If this cannot be
certified, refuse the entire projected preparation. The scale formula is
not itself the proof; the **recheck of actual B** is.

Therefore 0 <= B^T B <= I in the positive-semidefinite order. Basis vectors
are near-orthonormal in practice but exact orthogonality is unnecessary.

## 2. Bound omitted energy without reconstructing a residual vector

For exact real FP32 input vectors p,q and any certified contraction B:

~~~
p·q = (Bp)·(Bq) + p^T (I - B^T B) q
|p^T (I - B^T B) q| <= R_p R_q
R_x = sqrt(||x||² - ||Bx||²)
~~~

The second line is Cauchy-Schwarz in the PSD seminorm induced by I-B^T B.
It holds for all inputs, including a query orthogonal to the learned
subspace, not merely FIT points. No assumption of exact reconstructed
residual orthogonality is needed.

Actual stored coefficient vector a = fl32(Bp), query b = fl32(Bq). For D<=512
and CPU binary32 multiply/add (not GPU TF32):

~~~
||a - Bp|| <= e_p
e_p = gamma_(2D+4)(u32) * F_upper * P_upper + absolute underflow allowance
~~~

where F_upper bounds Frobenius norm of actual B, P_upper bounds ||p||, and
the L2 bound follows by combining component dot error bounds. Use the same
bound e_q for b. Compute lower projected norm

~~~
A_lower = max(0, outward_down(||a||_lower - e_p))
R_p_upper = outward_up(sqrt(outward_up(P_upper² - A_lower²)))
~~~

using downward/upward FP64 floating-point margins, zero clipping only
where mathematically justified, and refuse a nonfinite or negative residual
energy certificate. Query residual analogous. Cached per-row quantities are
stock native FP32 norm, full norm64 upper, residual64 upper, actual FP32
coefficients; error vector can be computed from the norm upper and global
basis certificate. No source reconstruction or target-dependent training.

## 3. Bound the exact original *native FP32* cosine

The projected screen computes d_hat = fl32(a·b). The exact real transform
difference is

~~~
(Bp)·(Bq) - a·b = (Bp-a)·Bq + a·(Bq-b)
~~~

so its magnitude is bounded by

~~~
e_p * Q_upper + (P_upper + e_p) * e_q.
~~~

Our total outward dot error is the sum of:

- R_p_upper * R_q_upper (omitted PSD form),
- both projection-transform error terms,
- gamma_(2m+4)(u32)*(P_upper+e_p)*(Q_upper+e_q) for projected FP32 dot,
- gamma_(2D+4)(u32)*P_upper*Q_upper for original native FP32 dot,
- absolute underflow and FP64 combination-rounding allowances.

Every term is nonnegative, bounded upward; supported norm/overflow ranges
checked before unsafe operations. Use exactly the stock source norm32 and
query norm32 binary32 product. If native product <=1e-12, the stock cosine
is exactly zero; no projected matrix dot or basis transform needed when all
rows of that fragment are zero-cosine. Otherwise divide the upper dot
interval by the same denominator, bound native division rounding and clamp
to [-1,1]. This does not claim projected scores equal native scores.
For a source candidate near a cutoff/tie, upper interval can be wide;
retain and rescore that candidate rather than guess.

## 4. Owner/current-source boundaries and memory accounting

Projection view source page/zone/role order, immutable basis arrays,
current bank revision and activation are pinned to one existing local
session. No held query influences B, no ranking weights learned. B and
coefficient arrays are temporary read-side state. If source or owner
changes, refuse and rebuild current authorized source; no hot-source
qualification bypass. Projection query context is private and reused only
within one call and identical actual query/basis identity across current
selected runs. No dormant source row or cross-query cache. Both final rank
and hashes come from original source pages.

For n source rows of native width D, projected rank m, retained numeric
bytes are n*(4m+20)+4mD+32 per block: FP32 coefficients, stock norm32,
norm64/residual64, actual FP32 basis, explicit numeric certificate reserve.
No projection index array is needed; R13 coordinate comparison includes
its actual selected/complement indices. Budget allocation is deterministic
proportional dimension fitting under same total retained ceiling, not
learned rank selection. Basis reads, query projection output, temporary
covariance/transform/gather scratch and setup/query allocation peaks are
reported separately. This retained ceiling is not total RSS or physical bus
traffic, and does not guarantee one-off setup or latency improvement.

Supported CPU IEEE FP32/64 only, no TF32/int accumulation or arbitrary
uncertified transform. If any assumption/certificate fails, screen refuses
rather than approximating. Caller may explicitly use existing direct exact
reader. No authority or default promotion follows simply from a valid bound.
