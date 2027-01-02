# R21 exact within-call multi-anchor envelope

For a fixed actual source page p and exact local stock-FP32 block q,
R20 provides a conservative upper native cosine bound U_j(q,p) from
each prior stock-dot anchor a_j. Each bound includes the actual
query-specific denominator, zero cutoff, error and source norm. Thus
min_j U_j is also a valid upper bound. This min is taken **per block,
per selected page**, not across global scores or ZAP weights. Summing
with the same conservative guard and applying current positive weight
cannot make a valid rank upper bound smaller than the exact rank.
Strict inequality only removes a row below threshold/incumbent; ties
are still scored. Final scores after anchor creation use the original
source block and original scorer, never the min or retained raw dot.

Each new snapshot is built by exhaustive current stock source read and
may emit its own current exact scores. The original request's typed
role/zone scope must cover all following requests (prevalidation).
Refresh is allowed only if its CURRENT actual request includes exactly
that entire original scope, so a refresh cannot inspect dormant roles
or zones. All source views are pinned to this serialized current bank
revision. Actual role order, local phase/chart, source identity,
activation pin, threshold and time/event remain separate for every
receipt. Grouped qualification only within identical actual activation
pin uses the same full census and source hashes as R20. If currentness
cannot be guaranteed, use ordinary qualified reads; never reuse an
anchor across calls.

Policy prelocked before outcomes: capacity 2 or 4, reduced explicitly
if the same numeric retained cap permits fewer. Each full snapshot
charges all arrays and queries, including its duplicate source norm
arrays; at capacity the oldest is discarded before creating a fresh
snapshot. With at least three remaining requests including current,
at least two steps since last build, previous non-build exact-role
survival >=.25, and minimum (across anchors) maximum (across current
blocks) relative query delta >=.65, refresh on the current full scope.
Anchor creation resets the survival trigger. No CAL/HELD fit and no
subsequent threshold tuning. The preliminary novelty probe uses only
query vectors, not source pages; its repeated query transform count,
query bytes and process CPU are explicitly reported.

The original R20 single-anchor API keeps its default path and return
type. R21 memory accounting is a numeric retained-data ceiling, with
sampled working allocation peaks checked against the same R20 working
envelope; not a hard system RSS guarantee. Evictions release references
before the new source scan. A return object contains exact receipts
and telemetry only, no reusable source geometry or currentness cache.
