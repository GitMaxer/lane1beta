# R20 exact repeated-orientation raw-dot delta certificate

This is a batch-local source reader, not a recurrent native decoder, authority
cache, predicted score or new knowledge fact. A caller supplies an explicit
finite serialized sequence of actual source-pinned code/activation requests
and optional local phase orientations. The HKB must remain current and the
caller serialize against writers exactly as for existing LocalReadingSession.

## Anchor and scope

Before any source payload scan, validate every actual request source/issuer/
revision/role mask, threshold, limit, selected ZAP subset and chart/delta.
The first request's authorized selected source zones and role blocks must
contain all later requested zones/blocks. Otherwise refuse the entire
optimized sequence, not invent source expansion or read dormant rows.
Later role-mask subsets and different actual activation weights/phase charts
are supported because bounds use the *actual* oriented native vectors.

The first query computes original native FP32 dot and stock norm on every
selected source role/pair block, plus outward FP64 source norm. Its first
rank is exact from that actual native scan, not from a prediction. Store only
raw native dot32, source norm32, outward norm64 (16 B per page/block) and the
actual anchor query vector and small numeric context. No full source matrix
copy, persistent anchor, or cross-call state. Future identical input still
rebuilds anchor on a new sequence.

## Upper certificate for another actual query

Let p be original stock FP32 source block, q0 the actual anchor query block,
q the actual subsequent query block (role fields or stock CountSketch pair).
Treat their stored binary32 components as exact real values. Let d0 be the
actual stock floating-point dot output from the anchor scan, not its clipped
cosine. The real dot difference is

~~~
p·q - p·q0 = p·(q-q0)
|p·(q-q0)| <= P_upper * Delta_upper
~~~

where P_upper is outward source norm and Delta_upper is outward query
coordinate difference norm. Compute the difference in FP64 on the actual
FP32 coordinates; account for binary64 subtraction roundoff explicitly via
norms of q and q0, then an outward norm. No assumption that query phase
increment is linear, monotonic, nearby or on the same chart is needed.

Both original native FP32 dots have absolute arithmetic errors bounded by
gamma_(2D+4)(u32) P_upper Q_upper (or Q0_upper) plus explicit absolute
underflow allowance for each multiply/add. Therefore conservative current
stock raw-dot upper is

~~~
d_native(q,p) <= d0_native
                + P_upper * Delta_upper
                + gamma_(2D+4)(u32) * P_upper * (Q_upper + Q0_upper)
                + underflow / FP64 combination-rounding allowance
~~~

Use the actual **NEW** stock query norm32 times cached stock source norm32
binary32 product, exactly the native denominator. Native zero cutoff
<=1e-12 yields score exactly zero, even when anchor cosine was nonzero or
anchor norm differs. Divide the raw-dot upper by the same denominator,
bound original native scalar division rounding and clip [-1,1].
No reuse of prior denominator or clipped score, and no approximation of
stock CountSketch query operator. CPU IEEE FP32/64 only, D<=512 and finite/
supported magnitudes; unsupported arithmetic refuses.

Sum conservative role/pair uppers in the native block order; threshold and
strict rank lower incumbent prune only impossible candidates. For each
remaining candidate recompute original current native role scores and then
original native pair scores, replacing their bounds before any further
pruning. **Every subsequent emitted block is rescored from actual source
payload even when q equals q0.** Prior exact raw dot is only bound data;
no later final score comes from it. Later actual ZAP weights and typed
activation pin remain unchanged, no query-specific source truth is minted.

## Currentness, costs and limits

Selected zone runs expose only current authorized rows of call-local anchor
scalar arrays; no dormant row or cross-query source digest reuse. Anchor
metadata source scope must cover each later selection and mask. Every item
gets a new source receipt and live source-census/hash qualification against
that item's original actual activation before batch returns. A source
mutation invalidates session, any partially produced local receipt and
current batch. Consumers must still requalify before later use if source
currentness could have changed, as in existing typed receiving seam.

The initial exact exhaustive source scan is expensive and is charged to the
first query, unlike a direct progressive top-k read. Anchor numeric retained
bytes = selected n*(16 per requested block) + actual anchor vector bytes +
16 numeric metadata reserve per block. Temporary request contexts, candidate
upper arrays and returned receipts additionally cost working memory; measured
allocation peak is a proxy, not hard physical RSS/bus cap. Source anchor
payload, later source payload, local scalar-array reads, anchor query delta
bytes, stock query operator counts, source hashes and qualification censuses
are reported separately. R13/R18 comparisons include actual preparation and
already-prepared score-only costs.

The bound can become close to one for large or reversed cue changes,
especially newly oriented interaction blocks. Safe degeneracy means most
rows are rescored and latency may lose to direct or existing certified
screens. That is a valid negative result, not a reason to reuse a previous
approximate rank. No automatic drift heuristic, refresh policy or runtime
default in R20.

The anchor source norm hot path computes the same outward certificate with
scalar FP64 squared dot of actual promoted FP32 values, scalar sqrt, and
upward factor 1+gamma_(2D+4)(u64)+16u64 followed by nextafter(+inf).
FP32 values promote exactly and their squared magnitudes are not subnormal
in FP64; supported magnitude/finite checks precede native FP32 dot/norm.
This removes per-row generic array validation/norm dispatch overhead without
changing the mathematical bound, original native dot or denominator.
Standalone helper does not accept a caller-supplied error factor.

Optional grouped qualification is a separate existing R01-b authority
optimization, not a dot/geometry shortcut. In a caller-serialized sequence,
each issued receipt keeps its actual source, orientation, activation and
selected scope. Group only by identical actual activation pin on the same
current source owner/revision, then call existing
`qualify_results(*group, activation=actual_plan)`. It checks every issued
member, complete live page census and each distinct emitted source hash
once per group. Different activation pins never merge. This defers live
qualification to the explicit group boundary and still refuses the batch
if source changed; no cross-call cache and no skipped consumer receipt.
Default remains per-item qualification. Grouped mode returns aggregate
census/CPU/hash stats; per-item qualification stats zero because the work
belongs to the group, not because authority was bypassed.
