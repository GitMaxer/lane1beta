# R23 contiguous authorized slab threshold certificate

At fresh R20 anchor creation, partition only the selected populated
zones into contiguous groups of 16 or64 source rows, never crossing a
zone boundary. The original source row order is unchanged. For each
active block retain extrema of its actual stock-FP32 prior dot
(m_min, m_max, min_abs), stock norm32 (n_min, n_max) and outward
true norm P_max. Each summary row retains 28 bytes per block plus
24 bytes for its group start/end/zone and 24 bytes per populated
zone-index record. All this is charged against the same numeric
retained cap before any source scan. Build consumes the existing
anchor arrays, not new source payloads; every reduction pass and the absolute-dot temporary write/read are
charged (36B/row/block), plus summary writes. No source authority is obtained from
the summary.

For a current query and its R20 chord context with true cue delta
norm upper D, every group source row's stock current raw dot obeys

   dot_current <= m_max + P_max*D + E_a(P_max) + E_q(P_max),

where the two stock native dot errors and positive underflow
allowance are included outward. Alternatively, with the R22
projection q=t*a+r, upper residual norm R, leakage bound L, anchor
squared norm interval A2_lo/A2_hi, define group lower/upper absolute
anchor projection using min_abs and max(|m_min|,|m_max|) and worst
E_a(P_max). Then source perpendicular norm and source projection
coefficient are bounded by the same R22 outward formulas with group
P_max. Choose m_max for positive t and m_min for negative t. This
bounds every row even if the group extrema originate from different
rows. It can be loose, never a factual estimate.

For the native denominator, multiplying stock norm32 extrema by
actual current stock norm32 gives monotonic stock FP32 product
extrema. For positive raw upper divide by conservative **minimum**
valid denominator (if mixed zero/cutoff, use universal positive cutoff
1e-12); for negative raw upper divide by **maximum** denominator.
If any row may fall below native cutoff, include zero in the upper
bound. If all rows are below cutoff, native cosine is exactly zero.
The current raw dot magnitude bound Q*P_max+E_q over minimum valid
denominator safely bounds FP32 division rounding. Outward operations,
native underflow allowance and clipping retained; unsafe orthogonal
geometry uses independent chord or refuses if that is also unsafe.

Sum the per-block group uppers with the same conservative guard as
R20/R22, including current actual active role and interaction blocks.
Reject a whole group only if this upper is strictly below the
caller's actual threshold; equality is retained. No guessed top-k
threshold or inferred incumbent. Survivors are refined by the
original per-row certificate and the original source scorer. Group
rejection does not mark a result incomplete because every row in
the group is certified below the actual threshold; ordinary rank
pruning and unseen-zone certificate semantics are unchanged.
Adjacent surviving groups may merge into contiguous source runs, but
never bridge a pruned or dormant gap.

Current source revision, role order, C/ZAP, phase and source pins
remain independent for every exact receipt. Grouped live
qualification still uses the complete current census and exact
winner hashes by actual activation pin. This is serialized-call-local
numeric data, not a persistent index, cache or authorization. The
group-level bounds cannot become final score, source evidence or a
complete top-k assertion. Diagnostics count a "false surviving
group" only when every subsequent row upper is itself below the
threshold (not inferred real truth); its row-upper reads are charged.

All counters distinguish source score/receipt bytes, qualification
hashes, group summaries and group scans, group build reads, observed
row upper bytes, query work and sampled allocations. The retained
cap is a logical numeric-data ceiling, not system RSS. No automatic
default or claim of semantics/physical spikes.
