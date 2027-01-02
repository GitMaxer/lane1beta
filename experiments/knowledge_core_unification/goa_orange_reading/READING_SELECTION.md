# GOA Orange exact reading integration map (R01–R15)

This package adds optional **read-side** operators over a real immutable HKB
page census. C uses the original 64D HarmonicCode entrance and native
CountSketch role/pair payload. ZAP is the actual separately issued current
activation, not a geometric score or a new source selector. No path changes
HKB facts, persists a duplicate knowledge store, generates graph edges, or
changes native synaptic weights. Local FPE orientation is optional and its
source/query/shift fingerprint remains distinct from the original entrance
and activation fingerprint. Real HAPT FPE semantic proxy was weaker than
strong Euclidean control (R01), so no FPE default follows.

## Explicit operator choice, not an automatic policy

| Actual workload | Candidate |
|---|---|
| One/few queries, tiny source view, no preparation budget | R01 LocalReadingSession.read (direct progressive exact native) |
| Role-specific native RACR consumer | R01 or R04 PreparedRoleSession.read_screened; R09 batch when multiple independent roles are required |
| Combined multi-role rank, existing canonical-only prepared role views | R10 HybridScreenSession.read_hybrid_C (lazy original pair refinement) |
| Repeated combined top-k, full prepared budget available | R08/R11 MultiScreenSession.prepare_C with packing="slab" and current authorized scope |
| Repeated combined top-k, middle budget between canonical and full | R12/R13 ResidualScreenSession, source-only selection_policy="energy" and explicit measured width (32 on C256 was useful) |
| Fragmented *current* selected zones in residual screen | R14 reuse_query_context=True; no benefit for one contiguous run |
| Explicit very selective caller threshold (e.g. HAPT 0.96), existing residual view | Optional R15 lazy_pair_threshold=True; R10 often faster for high-only reads, do not infer a threshold from top-k |
| Exact complete intersection of independent threshold clauses | R05 ConjunctiveSession; R06/R07 cost-order only if independent CAL/complete receipts already exist; refuse top-k/partial completeness claims |
| Selected-zone staged top-k | R03 carried exact incumbent and unseen-zone certificate; uniform energy can be worse than whole direct |

A combined multi-role score **must not** be passed off as an independent
role-specific RACR address. R09 returns separate exact per-role receipts
under the same actual cue/activation and retains every source/role identity.
Consumers must use the existing typed native gate rather than a new decoder.

All prepared views are ephemeral, explicit owner-bound options. For N C256
pages the FP32 role/full/residual32 retained numeric array budget is
respectively 268*N, 1096*N, 712*N+384 bytes (residual includes actual
selected+complement uint16 index arrays; role/pair preparation does not include
Python page-reference/view objects, temporary build scratch or live HKB
payload itself). On C512 recompute actual layout slices. The live retained
cap is enforced; temporary setup/promotion/gather/interval buffers are
separately measured and can increase total working memory. Full/slab
preparation reads only the currently permitted source scope; later read
sessions may select a subset, never dormant source rows. Source data volume,
local matrix bytes and query/copy/promotion logical traffic are different
quantities, not a measured physical bus-energy figure.

~~~python
# Current real Bank, original current 64D code and stock ZAP activation.
session = ResidualScreenSession(bank, max_prepared_bytes=explicit_cap)
roles = tuple(session.prepare_role(i, code, activation,
                                   storage="fp32", packing="slab")
              for i in (0, 1, 2))
residual = session.prepare_residual(code, activation,
                                    coordinates=32,
                                    selection_policy="energy")
read = session.read_residual_C(roles, residual, code, activation,
                               threshold=caller_threshold, limit=2,
                               reuse_query_context=explicit_fragment_choice,
                               lazy_pair_threshold=explicit_selective_choice)
receipt = session.qualify_result(read.receipt, activation=activation)
# At the receiving boundary, preserve source/role/actual activation identity.
# This combined score is not a role-specific address or decoder output.
~~~

No cross-call source digest, query projection or activation cache bypasses
authority. Prepared view source mutation invalidates the session; rebuild from
current native pages and demand a fresh activation. Every result used by a
consumer must be qualified on the same live issuer; multi-role batches use
qualify_results(*receipts, activation=activation) with whole page census and
all current winner hashes. Partial stages and threshold intersections retain
their explicit completeness/uncertainty semantics. A complete exact top-k
answer does not imply semantic truth or a complete threshold set.

## Qualification limits

R01–R15 tests and component benchmarks establish exact source identity,
native numerical scores/order, selective local matrix/role/pair work and
strict guard behavior, not native spike changes, trained language/readout,
knowledge acquisition, health inference, or new semantic geometry. Every
optimization is opt-in. HAPT source descriptors are genuine observations but
fixture events are detached; no live Flat training in this package.
CONSOLIDATION_POLICY.json fixes the independent MHEALTH actor-held validation
before raw acceleration descriptor extraction. The policy is a frozen
benchmark design, **not an automatic runtime dispatch default**.


## Independent qualification outcome

The frozen MHEALTH qualification is complete: two participant-disjoint HELD
sets, 18,432/18,432 prepared results matched direct across CAL+HELD (9,216
HELD), 48 exact stock-native oracle checks, and 2,110/2,110 unrelated pages
preserved after actual detached source revisions with all stale/foreign
guards. Medium-cap energy32 is useful for repeated broad all-zone ranks:
752,256 B vs1,157,376 B full view, ordinary HELD CPU ~2.6ms vs direct
23.5–27.36ms (full ~1.8–2.0ms). Fragmented context reuse has an incremental
benefit; canonical-only hybrid can be better on fragmented/high thresholds.
Very high threshold lazy screening reduces logical work, but does not solve
unknown semantics and may discard many known windows; no broad default.
See README R16 and detailed MHEALTH_CONSOLIDATION_RESULTS.json for all
negative/positive controls, source bytes, setup and memory tradeoffs.

## Optional R18 learned local projection screen

When source pair geometry is demonstrably correlated at a smaller retained
cap, R18 offers a source-only certified **contractive** PCA basis alternative
to R13 coordinate residual. The actual rounded basis is not assumed
orthonormal: outward Gram upper bound <=1 proves PSD residual form and
conservative FP32 transform/native scorer interval. Preserve canonical roles
for the stronger latency incumbent; all-block projection is experimental.
Every final rank and source still exact original native, no decoder/authority
change. HAPT and both MHEALTH independent held panels show substantially
fewer exact source slices at same cap but mixed CPU, especially fragmented
or wider views. Never activate by default. See R18 README,
PROJECTION_CERTIFICATE.md and R18_PROJECTION_RESULTS.json. Refuse uncertified
basis, unsupported arithmetic or stale source; direct exact fallback explicit.

## R19 detached cost advice (gate failed; no plan dispatcher)

Independent CAL did not clear required2% material advantage over explicit
simple guidance (−0.19% modeled amortized CPU, HELD −1.47% hypothetical).
No automatic selector or profiling. Profile features changed zero final
choices vs no-profile, despite charged source/CPU cost; model uncertainty
and conservative memory envelope missed some useful exact options. Use
PLAN_COST_GUIDANCE.md and existing explicit R16 decision guidance.
The gated advisory API returns no eligible model recommendation when CAL
fails. All authority/native scorer contracts remain unchanged.

## Optional R20 serialized nearby interaction

For an explicit short, caller-serialized sequence of nearby local query
orientations and a tight retained memory cap, R20 can bind a fresh
anchor within the original active source/role/zone scope and use only
conservative dot-delta bounds. Every emitted score is still exact
native FP32. No reusable source authority or cross-batch cache. Do not
prejudge an unseen result or use this with uncovered scope; the
complete batch refuses before scanning. Real HAPT/MHEALTH often favors
already prepared energy/PCA views; reversed or changing fragmented
cues can erase the advantage. If source-current serialization cannot
be ensured, use ordinary exact reads and individual live qualification.
An optional grouped mode shares the existing full census only within
the same actual activation pin and rehashes all unique emitted pages.
The grouped qualifier is available equally to strong direct/prepared
readers; this is not an anchor-specific authority optimization.
See R20 README and ANCHOR_DELTA_CERTIFICATE.md. No broad default.

## Optional R21 piecewise multi-anchor alignment

Only when a caller expects repeated/returning local orientations
inside one explicitly serialized first-scope batch, two exact source
snapshots may reduce score reads compared with R20. Four snapshots
are not generally better; every fresh snapshot is exhaustive, and
arbitrary large phase drift made the frozen refresh policy materially
worse. Prepared R13/R18 generally outperform it on real source
panels when their memory is available. Same actual pin qualification,
original stock scorer, no cross-batch caches or default. See R21
README, MULTI_ANCHOR_CERTIFICATE.md and raw locked results.

## Optional R22 exact projected spherical anchor

With a known reversal of actual signed coordinate/role orientations,
R22's outward orthogonal source-residual certificate can be far tighter
than an additive chord, at exactly the R20 retained source cap. Unlike
R21, no fresh exhaustive anchor refresh is required. Native mixed-role
reversal was the principal held gain; generic large FPE drift, ordinary
nearby cues and full-role negation did not justify broad dispatch.
The min-with-chord mode proves the tighter of the bounds but has extra
local traffic. Use the independent chord fallback for undefined
projection; unsafe arithmetic cannot authorize pruning. Existing
prepared R13/R18 often win real-source workloads. Exact original
source score and actual activation/source receipt remain unchanged.
See ORTHOGONAL_ANCHOR_CERTIFICATE.md and R22 locked results.

## Optional R23 slab threshold envelope

R23 is a narrow bandwidth experiment for a deliberately selective
caller threshold (especially mixed-role reversal) and sufficiently
large source bank. It never uses a guessed threshold or source
authority from metadata. In held panels local traffic fell substantially
at very high thresholds, but setup and diagnostic/group work often
erased CPU benefit; broad/correlated/fragmented cases did not justify
automatic use, and strong prepared R13/R18 remain alternatives.
No general latency default. Use original exact R20/R22 when uncertain.
See SLAB_ANCHOR_CERTIFICATE.md and R23 locked results.

## Optional R24 joint signed correlation-preserving threshold

Joint same-row group maxima tighten independent slab extrema,
especially correlated synthetic source and mixed-role reversal, but
full26/94-pattern preparation was too costly for short serialized
batches. Real HAPT/MHEALTH nearby improvement was modest, strong
prepared screens remain alternatives. Compact signs checked against
actual block operators; unsupported/zero/tiny falls back to R23.
No automatic default or semantic claim. See
JOINT_SIGNED_GROUP_CERTIFICATE.md and R24 locked results.

## Optional R25 explicit actual-request joint pattern inventory

A bounded plan may avoid building unused 26/94 patterns when the
whole actual serialized request list is already supplied. It plans
only actual signs/masks, no future query or source scores; missing
keys fall back to R23 exact. Same cap, actual preflight duplicated
query work charged, no retained vector/authority cache. Held metadata
and matrix MACs reduced sharply, but fixed setup and long preflight
overhead still prevented general latency/traffic promotion. Prefer
R20/R22 or strong prepared R13/R18 for general sources. No default.
See REQUEST_PATTERN_INVENTORY_CERTIFICATE.md and R25 locked results.

## R26 fused setup (preferred only inside optional R25 research arm)

R26 replaces the R25 joint pattern build kernel with one nominal
clipped stock quotient and signed incidence, uniform certified
outward error. Same actual pattern inventory/source arrays/metadata
and exact final scorer; independent oracle and held parity.
The isolated setup kernel is demonstrably leaner in allocated work,
MACs and audited logical operation bytes. Full reader CPU is noisy
and real source performance still does not justify joint geometry
default; use R26 instead of its old reference builder only when
explicitly experimenting with R25. No automatic dispatch or source
authority change. See FUSED_SIGNED_BUILD_CERTIFICATE.md and R26
locked results.

## R27 detached source-cell + model precision certificate

This is **not** a native 64D reader or source receipt. It combines
explicit G109 local triangle cells and actual GEO41 nested model
coefficient error in a strict pairwise numeric gap for supplied
candidate inventory. Shared error at low model precision improves
certification vs independent intervals; joint cap8 recovered
72/72 full numeric winners with lower model bytes than fixed16
but more source bits, and bulk/direct controls often beat staged
transport/CPU. Missing geometry unresolved/refused. Use as
research-only advisory, no source authority or native default.

## R28 coarse compact cell prefix (detached numeric research)

CAL-locked depth3 + joint round8 substantially reduces transport
and repeated numeric work vs step-only R27 at cap8, with 72/72
strict numeric parity and slightly fewer actual transport bytes
than fixed16 bulk (57/72). Bulk/direct still much faster; cap4
coverage tradeoff and missing facets unresolved. Source packet
prefix and model/round replay exact; no source/fact/native
authority. Do not equate transport byte proxy with HKB I/O or
actual physical cognition. No automatic runtime default.
