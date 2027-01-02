# Explicit public exact sparse replay and complete-only gate

## Scope and compatibility

No defaults changed. Existing `NavigationIntent` and ordinary
`ScreenedNavigationIntent` behavior remains unchanged. Added optional
`ScreenedNavigationIntent(navigation_intent, method='exact_sparse')`.
It runs the exact existing producer, independent sparse-coordinate
replay (same full validity checking/normalization and exact fsum scores),
then existing independent request binding, current typed-slot extraction,
source/object filtering, tie/rank and alternative semantics. No early
overflow exit in this mode: ordinary truncated candidate sets and ranked
partial results are preserved. Existing adaptive spread default unchanged.
Dense cues incur an extra 64-unit support check, so do not select sparse
unconditionally.

New `CompleteGeometryGateIntent(task, method='early' | 'early_sparse',
role_partition=True)` is explicitly a **geometry-only gate**, not
`NavigationIntent`, never a requested partial rank/slot read. Requires a
nonempty actual expected scope pin and unfiltered role menu (reject
source/object constraints rather than silently ignoring them). Uses the
same current actual HKB binding, exact final owner/generation/context/scope
pin and cap; on overflow outputs only independently replayed distinct
k+1 witness indices and lower bound (exact total unknown), not candidates,
alternatives, role observations or native actions. On complete gate,
returns full verified candidate set and optional audited role applicability
only. A subsequent actual typed slot query is required. Public result
purpose/cost scope explicitly distinguish gate-only work; no generic
independently certified truth or execution permission. Fast menu delegates
to the existing full dispatcher for these intents, no special shortcut.

Minimal three-hunk `cognitive_menu.patch` (apply contextually rather than
overwriting central file). Sparse replay moved into navigation_screen to
avoid a circular dependency; detached overflow module imports/re-exports
the identical kernel. Previous gate benchmark/report reproduction remains
valid. No Orange, HKB, native or other branch changes. Geometry supplied
by explicit test fixtures only; no actual authored owner-issued 64D batch.

## Public qualification

Actual pinned HKB core SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.
16 prior focused tests + 4 new public test methods passed. 39 actual
test Maps spanning 13 geometry/uncertainty families × eight cap values:
full exact result, independent candidate count/membership, source
filters, bitwise candidate scores and exact alternative parity. Lower
caps cannot expose unverified candidates; no execution or identity.
Additional actual domain mismatch, source absence, malformed/unknown
candidate, stale owner/generation/context/scope, missing actual binding,
resource caps, explicit gate input validation, and exact fast-menu
delegation checks. When overfull, ordinary exact_sparse still returns
ranked partial alternatives; the separate gate returns refusal-only.

Fresh second public benchmark: 180 actual HKB test Maps (90 CAL, 90
HELD), 10 geometry fixture families, three sizes, three candidate orders,
six equal budgets, four methods. 4,320 public end-to-end logical read
trials and 7,695 independent alternative/bitwise-score comparisons,
zero wrong or cap violations. All high-budget outputs identical to
existing full exact public read; this includes intentionally incomplete
candidate batches and unresolved/conflicting slots.

HELD sparse family (nine six-coordinate cues):

| Budget | Existing exact / screened / adaptive-spread | Exact sparse |
|---|---:|---:|
| 32,768 | 3/9 complete correct reads | 6/9 |
| 65,536 | 6/9 | 9/9 |
| 1,000,000 | 9/9 | 9/9 |

Full available budget median logical work in public read:
45,452 -> 28,812 (-36.61%, 1.58x), including both geometry scans,
current request binding, actual typed slot extraction/verification,
and source interpretation. Across all held queries at cap32,768:
complete candidate reads 15 -> 18, exact full-contract reads 33 -> 36.
At full cap all held 90/90 public outputs exact, only 36 inherently
complete due to overfull/invalid/no-hit cases. Dense duplicate negative:
63,545 -> 63,609; overall held median 62,114.5 -> 62,006, still more
expensive than adaptive spread 57,577. Therefore explicit sparse
selection only, no broad default or adaptation claim.

Overflow witness gate-stage results remain separate in
NAVIGATION_OVERFLOW_GATE_REPORT.md: no positive early top-k shortcut,
4.50x reduction only for independently verified k+1 refusal compared
with strong late scan/witness. Public integration qualified as an
optional API, not actual native execution/learning or external geometry.
