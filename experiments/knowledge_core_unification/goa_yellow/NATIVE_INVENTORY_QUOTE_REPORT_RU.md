# Native inventory-materialization upper quote (separate resource accounting)

Existing capacity pin refuses oversized stock inventory but leaf caps alone do not describe repeated materialization. At exact current shared stock ABI (native_knowledge_core.py blob567c6456, native_knowledge_coordinates.py blobf19189b0, native_knowledge_port.py blob446c8120; prior cross-branch audit), the public pages property sorts/materializes tuple of ALL pages. Stock acquire and restore enforce number of pages <= public declared capacity C. No inventory enumeration to derive quote, no copied index/private bank access, no stock edits.

## Exact supported call graph
Current lease must have exactly canonical three addresses R=3 (role order independently checked). One CoordinateView.validate recomposes the lease, one _field/_page per address = R calls to bank.pages. plan_role_read upper: initial validate R + each role's _page and _field (2R worst all active) + trailing validate R = 4R. Native_page_geometry constructs from one supplied Page payload, no bank.pages. Capacity/revision/clock/source pins are cheap checks, no pages access. Failed/partial plans may use fewer calls; no extra full-graph search for quote.

| Single local detached adapter pass | Getter upper for L distinct leaves and S supplied selected-acquisition receipts | Page-reference upper |
|---|---:|---:|
| NestedNativeGuard | L(1+R+4R+R)=19L | 19LC |
| ExternalAssociationAdapter.admit | L+S | (L+S)C |
| RecursiveSourceGuard | 2L+LR+4LR+LR+S=20L+S | (20L+S)C |

External source lookup uses one bank.pages; each supplied selected acquisition verifier performs one current Page membership getter (verified original stock API; mandatory S=L for LIVE). Recursive observed source contract and native geometry page lookup account two explicit getters. Logical repeated occurrences deduplicated to actual distinct observed leaf receipts, preserve order/rank/group but do not inflate native plan count; role count exactly 3. Native-shaped leaf hard bound<=21, declared capacity<=4096 remains existing conservative cap. Quote scope pinned stock source only; if stock call graph changes, independently revalidate. Unsupported arbitrary Python monkeypatch or direct private bank corruption not within bound.

NativeInventoryQuote reports adapter/leaves/roles/selected receipts/capacity/getter upper/page-reference materialization upper. Optional caller max_page_references is per preflight pass (including independent issue and consume passes, not shared total). Cap checked after exact proof/current external batch shape, BEFORE any adapter-owned expensive stock getter or role plan call. Independent capture/current authorization callback invocations are external/unmetered; if external adapter is used inside capture_current it has its own cap per invocation, not charged to nested quote. No budget refund or physical/CPU/ATP equivalence. Does not count sort comparisons, hash/geometry work, external proof/receipt callbacks, native ticks, delivery or decoder.

## Actual pinned stock getter instrumentation, detached fixture only
test_native_inventory_quote.py temporarily observes original public pages getter (returns original tuple unchanged):
- nested L5,S0,C5: 95 getters, 475 actual materialized page references, upper475.
- external L5,S1,C5: 6 getters, 30 actual refs, upper30.
- recursive L2,S2,C2: 42 getters,84 actual refs, upper84.
- Each quote−1 refuses before **zero** page getter calls. Cap exactly quote admits same detached plan, no native activation. Prior no-selected fixture retains 95/5,5/5,40/2 getters. Same issue/consume quote requalifies per pass; ticket replay refused. Explicit conservative sparse quote L2/S1/C100 yields 41×100=4100 upper; no actual sparse inventory read needed.

**21 passed +47 subtests, 0.90s** pinned HKB actual core plus stock synthetic acquisition fixtures. No actual teaching, physics, HKB authority or production source association claimed. No branch or runtime changes. Files changed only goa_native.py, nested_handoff.py, source_association.py, recursive_source_association.py + test_native_inventory_quote.py. External owner still must independently verify original source/cut/law and real physical receipts; no activation.
