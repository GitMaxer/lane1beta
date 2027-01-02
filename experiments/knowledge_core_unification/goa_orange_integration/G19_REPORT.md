# G19 – budgeted additional target reading

The caller supplies explicit target HKB packets (scope, context, time, predicate,
role and expected anchor). The current cross-space overlap ranks the order of
additional calls, not the unread complement. Each admitted result contains
the exact observed target geometry and query source lineage; wrong/unknown
anchors refuse, stale support refuses before target reads. Complete ranking
requires all supplied targets observed, not an interval winner. No HKB write,
graph traversal, native execution or semantic claim.

Three independent controlled fixture seeds, three rectangular chart widths,
27 query panels, 12 target candidates, independent FIT/CAL/HELD. Every
target packet used for oracle audit after ordering; no HELD tuning.
At 1 target read, overlap found actual nearest 21/27 vs fixed 3/27/random
4/27; at 3 target reads, 27/27 vs 8/27/3/27; at 6, 27/27 vs 15/27/16/27.
Mean squared-distance regret at 1 read 0.000386 vs .02163/.03280; zero
at 3/6. These are synthetic geometry through real HKB API, not natural-world
generalization. All returned ranks remain observed-subset-only.

**Cost rejects default:** 3 target calls require 76 total HKB calls (including
FIT/CAL and source-current projection) and median 129.10 ms, while full
12 target reads require 13 total calls and median 5.90 ms. No overall
read or latency saving. Target-only budget may matter if already qualified
within a single atomic context; must measure exact same-budget baseline and
charge shared setup, not assume a reusable authority lease. Full direct
default is strongest here. G18 bounds did not narrow; reading the unknown
dimension is a better epistemic choice than claiming a conditional answer.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_active_target_read
