# Exact requested view binding: independent extraction robustness audit

Scope: GOA only; actual source-pinned HKB Ultimate core SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.
No global geometry, HKB mutations, native execution or facts promotion.
This is a fault-injection audit of internal extraction-result boundaries,
not evidence an external caller can monkeypatch trusted code.

## Defect and minimal repair

A valid current GraphView is independently verified relative to its own
declared owner, generation, context, scope pin, role menu, depth and seeds.
That is precisely the standalone verifier contract; it does not bind a
view to a separate caller request. In the multi-role navigation wrapper,
a valid producer view extracted from another existing scope in the same
current HKB Map could survive this replay and be interpreted as the
requested scope. In the context comparison wrapper, nonempty foreign rows
were rejected by row context checks, but a closed missing slot from a
different scope has no row metadata and could survive. A correct actual
lookup in an unintended scope is not a correct answer.

The shared `matches_direct_view_request` helper binds exact owner,
generation, context, scope pin, ordered roles, depth and domain-dispatch
mode. Direct requested known seed metadata must be an ordered prefix of
the declared subjects (partial output) or exactly all subjects (complete).
Direct seeds must have no synthetic zone/score metadata before attaching
separately independently qualified geometry hits. This is separate from
the existing actual current-slot verifier, which remains unchanged.
Preflight is charged 1 + number of authorized roles + number of seeds;
low cap defers/refuses rather than relaxing it.

Applied to multi-role union and per-role, all context extraction modes,
screened/exact single navigation (before attaching geometry), and
clarification menu extraction. Legacy standalone navigation_read has
its own self-declared selected-batch semantics and was not changed in
this focused patch. Compact grouping inherits the fixed context base;
it still validates membership/signature/expansion over independently
closed same-call receipts, not an external caller-supplied receipt.
No claim of defense against arbitrary in-process malicious code,
forged owner names, or independent geometry authentication.

## Verification

- 76 existing focused tests across extraction, navigation screen,
  multi-role, context comparison/groups, clarification/followup passed.
- 5 new test methods passed. Actual current HKB Maps generated with varied
  seeds, scope/role/domain mixtures, source and object constraints,
  duplicate geometry and exact ties. No source code alterations.
- 110 internal foreign-view fault injections: 10 Maps × both multi-role
  modes and single-role exact screen; 10 other Maps × 4 context modes ×
  direct or compact grouping. Each injected current view was itself
  valid and independently replayed true in the foreign scope. Every
  requested wrapper refused or withheld its entire group/role answer.
  Context foreign scopes contained only an unrelated anchor, so actual
  requested named slots were all closed-empty in the foreign scope.
- Five self-declared valid mismatched views with role omission, seed
  omission, seed reordering, different depth, or another scope all
  independently replayed true and failed exact caller binding.
- 20 actual Maps × 8 row/slot mutations × 4 caps = 640 forged replay
  checks (omitted edge, changed source/object/generation/context,
  duplicate row, shortened slot IDs, omitted slot), all refused;
  40 stale/foreign-owner checks refused, including same scope content
  hash after unrelated global revision. 80 valid view budget boundary
  replays respected cap and completed exactly when sufficient.
- 25 generated actual context Maps and 25 generated actual navigation
  Maps, 6 caps each = 300 wrapper runs. Independent raw HKB slot and
  cosine candidate oracle, exact role source/domain/conflict/missing
  semantics, pair reconstruction, partial output and omitted-role
  invariants; no mismatches or cap violations. These are engineering
  property cases, not a population-wide theorem or measured speedup.

Status: proposed default-off GOA correctness hardening, no native or
knowledge commitment authority, no modifications to HKB or other branch.
All modified files staged for integrator.
