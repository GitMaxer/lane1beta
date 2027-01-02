# R24 same-row joint signed group maxima

R23's sum of independent per-block maxima can be extremely loose:
each maximum may come from a different source row. R24 preserves
actual joint source correlation using compact group directional support
functions of a bounded set of masks/sign patterns. It never asserts
that independent extrema came from the same row.

For each literal actual source p and anchor block a retain stock raw
dot d_a and stock norm32 n_p, n_a as in R20. For valid anchor stock
denominator D_a=fl32(n_a n_p)>1e-12 define mathematical clipped ratio

    c_a = clip(d_a / D_a).

This is a ratio of two literal stock FP32 values, not an assumption
about exact real dot or unit source norm. Its outward FP64 interval
comes from down/up of the FP64 division, clipped monotonically.
For each actual source row and each supported pattern (active role
mask and signs of all active role/interaction blocks), sum corresponding
signed interval uppers **on that same row**; store the maximum over
rows in each contiguous authorized group.

The vectorized build uses a binary FP64 incidence matrix choosing
one of positive/negative clipped interval uppers per block. All
incidences are exact 0/1, each column selects at most six terms of
magnitude at most1. FP64 dot error bounded by gamma_(2K+4)(u64)*6
(K<=12 padded columns) plus positive safety margin. Apply this
uniform outward error after per-group maximum, then store one outward
FP32 ULP above conversion. This preserves the same-row support bound;
source rows are not permuted. It requires no full Clifford algebra
or learned classifier. 26 compact role-consistent patterns or all94
independent patterns maximum (3 singleton masks, 3 two-role masks
with their pair block, one full mask). The compact option is eligible
only if independently measured current block signs match a stored
pattern; it never infers pair sign from role signs. Missing pattern
or unsupported arithmetic falls through to R23.

For current literal cue q with stock norm32 n_q, choose any actual
sign epsilon (nominal FP64 anchor/query dot sign), and finite
representable lambda=n_q/n_a (need not be exact real division).
Let R bound true ||r|| for r=q−epsilon*lambda*a using the actual
FP64 residual and outward multiply/subtract error. Current stock
raw dot d_q satisfies

    |d_q − epsilon*lambda*d_a| <= R*||p|| + lambda*E_a + E_q,

where E_a/E_q are R20 stock-dot error allowances including underflow.
If actual anchor/current stock denominator products both exceed
1e-12, these are normal FP32 products with relative multiplication
errors bounded by u32. The ratio rho=lambda*D_a/D_q obeys outward
intervals formed from lambda*n_a/n_q and (1±u32) endpoints. Let
K >= |rho−1|. With x=d_a/D_a, z=d_q/D_q,

    |z − epsilon*x| <= K|x| +
                         (R||p|| + lambda*E_a + E_q) / D_q.

Group metadata holds upper max |x|, upper max ||p||/n_p
(using R20 outward true source norm), and validity of every anchor
product. Current minimum stock denominator comes from the actual
group min n_p times n_q. For valid groups, uniformly
||p||/D_q <= max(||p||/n_p)/(n_q*(1−u32)).
Thus the transferred error, including actual current stock division
rounding from an independent magnitude bound on z, is a conservative
per-block scalar/array. Because clip is monotone, odd and
1-Lipschitz, native current score <= epsilon*c_a + transfer_error.
Summing transfer errors and adding the precomputed **joint same-row
signed max**, divided by actual active block count, bounds every
current row. Outward arithmetic throughout with explicit zero/tiny
or non-finite fallback. No ideal normalization, no assumption about
source correlations or hidden pair polarity.

Joint-first strict actual caller threshold, then independent R23
orthogonal group bounds only on surviving contiguous group runs,
then original R22 per-row bound and native source scorer. Group
rejection therefore never weakens the valid R23 group decision:
where joint is loose/undefined, the same independent R23 still
runs. Never cross dormant or pruned gaps. No guessed incumbent,
no final approximate score, no authority or cross-batch currentness
from summary metadata. Full actual source pin/role/phase/activation
qualification is unchanged. Consumer source revision remains live.

Metadata: each pattern key is charged 16+2*active block count bytes
(packed logical descriptor), 4 bytes/group stored outward value,
and 17 bytes/group/block for the two outward FP64 maxima and
validity. The existing R23 group metadata is retained for fallback,
all prechecked against the same cap. Vectorized build reports
logical array input/output/interval traffic and padded FP64
multiply/accumulate count separately; source anchor scan unchanged.
Temporary row interval arrays, incidence and score matrices are not
retained. Query FP64 transform work, joint group scans, surviving
independent scans and false-survivor diagnostic bytes are explicit.
Logical numbers are not physical memory-bus or system RSS metrology;
representative working allocation peaks are separately measured.
