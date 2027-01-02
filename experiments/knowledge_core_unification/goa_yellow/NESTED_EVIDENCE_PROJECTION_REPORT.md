# Exact projected nested evidence repair frontier

For ordinary nonpairwise independence, actual leaf-source identities outside
the union of all selected Law fit groups, candidate observed head groups and
caller exclusions cannot affect any source compatibility decision. Projection
of the actual leaf set onto that relevant subset commutes with leaf union;
every future selected fit set and exclusion lies in it. The repair multiset
and fit/revalidation state remain unchanged. Consequently an existing actual
source outside the relevant subset can dominate an unnecessary hypothetical
repair without discarding any compatibility possibility. A per-head scalar
search may use the even smaller relevant subset of the current head group
plus fit/caller groups. Strict pairwise leaf disjointness cannot project
identities away and is explicitly ineligible.

`projected_shared_frontier` and `projected_repeated_frontier` are optional exact
modes. Full actual observed leaf-group provenance is reconstructed from each
chosen actual witness DAG, not reported from projected masks. All output plan
shape/role/guard/source/fit/multiplicity/revalidation witness checks remain
independent. Projected modes additionally require independent witness-free
complete minimal repair frontier verification
(`nested_evidence_frontier_verify.py`): fresh exact current slot index and
selected Laws, independent endpoint repair antichains, observed/conditional
proof dominance only for subsequent child use (conditional root separate),
complete route inventory/minimal OR alternatives/min counts compared. No
producer frontier or witness history used. An omitted otherwise minimal
alternative, incomplete table or budget exhaustion cannot emit a qualified
frontier. Original full modes may enable the same independent verification.

The planner still never traverses an unknown missing link, requests an
invented object or source identity, or adds HKB observations. A fresh head
request remains a known conditional target with actual external verification
required. Any currently reachable competing Law using query-scope fit pins
still requires external revalidation after added observations.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_evidence_obligations
python -m goa_yellow.benchmark_nested_evidence_projection --hkb-core /path/to/core.py --json nested_evidence_projection_metrics.json
```

13 actual contract tests in the extended module, including complete current
unknown questions, synthetic actual observation revisions, global competing
fit scope revalidation, pairwise multiplicities, projection full actual
source reconstruction and independent frontier parity, exact caps including
independent frontier work, projected strict-pairwise ineligibility and
independent omitted minimal alternative rejection.

## Fresh source-heavy panel and strongest scalar control

108 fresh actual HKB Maps with 1/4/8/16 observed head-source groups,
0/2/4 irrelevant leaf source alternatives and sibling-fit obstruction,
guard obstruction and relevant-only controls. 3,456 matched total-work
trials, zero wrong definitive outcomes. 108/108 exact full independent
projected shared and strongest projected repeated/scalar parity against
independent exhaustive proof-tree oracle. 869 inclusion-minimal alternatives.
Actual synthetic external evidence revision checks on selected plans:
66/66 support under unaffected fit scope,31/31 same-scope fit changes refuse
stale law declarations (never repin). No missing target fabrication.

All four controls receive identical strict current independently complete
source qualification, same independent projected minimal frontier verification,
full actual plan witness verification and final pin. The full scalar
baseline is strong memoized per-head search; projected scalar further removes
outside-current-head irrelevant groups and is stronger in some cases.

| Total cap | Projected shared | Projected scalar | Full shared | Full scalar |
|---:|---:|---:|---:|---:|
|8192|51/108|40/108|24/108|19/108|
|16384|87/108|80/108|45/108|34/108|
|32768|98/108|99/108|63/108|50/108|
|65536|101/108|104/108|77/108|65/108|
|262144|107/108|107/108|102/108|83/108|
|10000000|108/108|108/108|108/108|108/108|

Unrestricted median end-to-end logical work 8,756.5 projected shared vs
9,609.5 strongest projected scalar (-8.9%),20,958 full shared (2.39x lower),
44,159.5 full scalar (5.04x lower). Source-heavy cases show large exact
reductions, but projected scalar has slightly better coverage at certain caps.

| Irrelevant source alternatives | Projected shared | Projected scalar | Full shared |
|---:|---:|---:|---:|
|0|8,315|9,050.5|8,151|
|2|7,546.5|8,826|24,701.5|
|4|11,322.5|10,415|181,216.5|

At zero irrelevant groups projection shared slightly loses to full shared.
Relevant-only control 12,830.5 projected shared vs12,779.5 full shared
(negative); projected scalar10,745.5. Original initial guard-blocked shared
frontier negative remains in its separate report; this new source-heavy
projected guard-blocked median6,733 vs projected scalar8,518. The quotient is
exact but its performance advantage depends on actual irrelevant group
mass and number of head candidates. Keep explicit optional modes and the
strongest scalar control, no universal default or native efficacy claim.
