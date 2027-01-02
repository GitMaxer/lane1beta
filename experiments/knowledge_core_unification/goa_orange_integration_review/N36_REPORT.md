# N36 — independent triangular wire/vectorization and joint support review

Exact review executable source G76 2298ccc098057952551cadbe12ebe72812efa4fa
(G75 08047e5e2396c84d929d71104b1a569c843fa1f2, G74 ancestor).
Independent focused suite **5/5 passed**. No central implementation
edits, graph/native changes, or source/semantic authority.

## G74/G76 exact geometry and wire

Compare scalar and vectorized paths, requiring exact byte equality
of vertices, offset and signed-scale arrays, immutable backing
arrays, path IDs, logical bits and canonical wire. Both decoders
must return identical geometry. Exhaustively enumerate all 1,365
paths at depths 0–5, mixed within blocks of 64. Use all 561 simplex
points on dyadic 1/32 grid plus adjacent-nextafter corner ties,
near-simplex and missing points, inspected in D1/9/24/64 groups
with heterogeneous random depths. Further 30 random D64 panels
through depth16, near-unit sums. Full uint32 depth16 path IDs and
canonical maximum mixed 301B vs uniform 261B both exact.

Actual live HKB D64 mixed-depth source: 12 independent precision
inventories; scalar/vector current receipts, source pins/frame SHA,
cold receiver orientation and wire all exact. On separate actual
source fixture, one true read per issue/receiver, exact source
identity, typed role tuple and accounting. No owner mutation by
read/receiver. Same-value revision preserves numeric triangle packet
but changes source proof/binding; previous live wire refuses and
cold historical snapshot qualifies only that historical owner.
Forged valid triangle cell and invalid provenance cannot pass
canonical source reissue. Missing facet positive depth refuses,
zero allowed as whole simplex. Alias preserves exact receipt;
wrong identity, reverse role, foreign namespace and revoked source
deny. Malformed header/flag, noncanonical uniform-in-mixed form,
padding, dimensions, packet length, receipt framing and oversized/
invalid depth inventory refuse before actual HKB reads.

No numeric discrepancy found. This is a geometric transport result
and receiver-relative currentness, not a physical clock/lease,
native 64D signal, trained discrimination or permission to act.

## G75 joint triangular support

Independent 540 weighted support comparisons with actual triangle
active-edge/plane optimizer: 60 products D1/3/9/24/64, three
multiplier families (mixed, only-linear, only-ball), scale
1e-200/1/1e200; metric weights 1e-8..1e6. Oracle minimizes each
convex quadratic over actual recursively constructed midpoint
triangle, considers interior, edges and vertices, then evaluates
actual stock linear and ball objective. Nonnegative normalized
multipliers and tangent lower bound remain valid even if proposal
point is nonoptimal. All padded lower bounds conservatively under
oracle and known complete points. Near-simplex admitted values,
depth16 large cancellation and tolerance zero remain safe.

Joint-only incompatible linear+ball example excludes with three
solver calls while independent/separate/caps 0–2 remain unresolved.
No claimed false decision on feasible large-radius control.
Certificate lower independently checked against actual oracle;
invalid NaN/negative/overflow/wrong shape multipliers reject.
Monkeypatch invalid solver proposals cannot create exclusion.
32 aggregate violations accepted; >32 raises before solver under
already bounded individual family limits. Minor bounded resource
note: current _prepare computes independent triangle membership
before aggregate violation check. This costs bounded work on rejected
inventory (families individually at most 16), not an unbounded
allocation or false proof. Optional preflight-before-geometry
improvement, not a semantic or security defect.

No solver status alone is a proof, and no inferred source identity
from a triangle cell. Native/source contract remains unchanged.
