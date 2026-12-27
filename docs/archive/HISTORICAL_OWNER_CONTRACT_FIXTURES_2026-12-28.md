# Historical contract fixtures — qualification without runtime edits

Base local `1a315fd` (not published). On both public `a1666d0` and this
candidate, an expanded read-only audit found identical legacy failures:
credit 10, replay 1, clock/physiology 12 across 20 modules. Nine numerical
derivative/replay failures have a separate candidate for stale
normalization-aware adjoint and are NOT hidden here.

This commit repairs only 14 stale test expectations/setup contracts in
five still-present tests, and explicitly exercises these tests in the
historical CPU gate. No production code, altered tolerance or skipped
assertions.
- Tiny synthetic recovery owner initializes the explicit neuromodulatory
  reference as current native fixtures do, then actually trains and
  executes production recovery.
- First-event dwell fixture uses real IntegrationConfig and its admission
  (tick stub is unchanged).
- SLL pending receipt must be consumed before restore; restored clocks do
  not reissue a consumed forward. Both failure paths and single successful
  learn are asserted.
- Shared deterministic branch kernel diagnostic cannot alter native
  geometry; exact legacy assignment accepted, changed geometry rejected.
  Dense equality remains checked for both geometries and after attempted
  writes.
- Old unit-population code is redundant on current normal unit population
  forward; test this equivalence explicitly, while source-clock still
  differs and all other scope/ablation checks remain.

Independent actual tests: 34 pass, 4 subtests, 9.04s one CPU thread.
No main publication in this isolated research checkout.
