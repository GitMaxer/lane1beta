# GOA-YELLOW · precharged independent structural audit

## Implementation and boundary

`budget_audit.py` adds independent budgeted verifier APIs while preserving
every previous solver/verifier entrypoint. Uses one bounded ID index per
audit, canonical witness mask, explicit hard-forbidden intersection,
positive-degree checks, and exact canonical enumeration of unresolved
pair masks for relaxed witnesses. Maximality is checked by intersecting
positive neighbor masks of every member with the outside-witness mask;
empty intersection iff no one-vertex clique extension is possible.
No external-vertex quadratic scan. Component partition is checked for
complete vertex partition and no positive cross-edge. Optional root proof
checks every incumbent-dependent elimination round, full color partition,
and (where supplied) every active group's cross-value hard prohibition.
It independently proves the explicit root upper only. Merely validating
a solver's complete flag does not independently replay its traversal or
establish omitted enumeration completeness.

Every declared logical scalar/schema/lookup block or fixed graph-width
bitset-word operation is charged **before** its use. The meter's exact
count is determined by this operation schedule; not hardware instructions,
wall time, HKB access, biology or native ATP. Graph construction and
upstream current-HKB provenance/closure are not bypassed or counted here.
`AuditReceipt.ok` true only for fully verified receipts; `budget_exhausted`
distinct from malformed/tampered `refused`. A partial checked-witness
count is diagnostic and never admitted. Independent-optimum flag is true
only for a root witness meeting an independently validated upper.

APIs: `audit_search_result`, `audit_hybrid_result`,
`audit_relaxed_core`, `audit_enumeration_result`,
`audit_component_enumeration`, `audit_root_certificate`; each takes
`solver_budget` and independently limited `audit_budget`. The caller
must verify `receipt.ok` before using any candidate. Shape-safe upper
helper `worst_case_audit_reserve(n,kind,...)` covers valid receipts with
expected shape/parameters; invalid receipts may stop early or hit refusal
without any unsafe admission. Includes full lookup construction and
wrapper checks. Relaxed reserve uses max legal missing-pair count
`floor(n * allowed_non_neighbors(n) / 2)`, not blind n²;
root and component proof reserve includes their extra validation.

## Tests

Locked protocol SHA256
`ed5a2e274ea17652b67286be587abc0cea976aa105d6414c78e774d7b09a825d`.
**7/7 new audit test groups; 36/36 combined operator suite** including
pinned HKB. Old/new agreement on direct/hybrid/root maximum, k-plex/QC
reference and pruned, Pivot BK/degeneracy and component enumeration;
exact measured audit cap succeeds, one unit less explicitly refuses,
zero refuses. Shape upper also tested for full dense clique and all-
unknown k=n witness at n64/128/512. Tamper controls cover wrong operator/
budget/work/upper/status/parameters, dropped/extra missing pairs, hard
conflict, duplicate/noncanonical/nonmaximal witnesses, output cap,
false component partition, forged root degree/color/group proof.
Targeted legitimate lazy group proof verified, changed forbidden pair
to unknown refused; no benchmark claim from this mechanism test.

Actual pinned typed HKB implementation (root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`):
six authored observations; duplicate same-value, conflicting alternative,
typed relations. Actual current FactGraph builder work21 record/pair
units, not included in audit. HKB version unchanged. At search cap100k:

| Operator | Actual audit units | Safe shape reserve | Prior menu reserve |
|---|---:|---:|---:|
| Direct maximum color | 65 | 117 | 169 |
| Hybrid static maximum | 83 | 135 | 169 |
| Root independent certificate | 139 | 318 | 169 |
| k-plex reference | 132 | 190 | 169 |
| k-plex pruned | 150 | 208 | 169 |
| QC reference | 74 | 166 | 169 |
| QC pruned | 92 | 184 | 169 |
| Pivot maximal enumeration (4 witnesses) | 210 | 1789 | 2704 |
| Component maximal enumeration (4 witnesses) | 293 | 1900 | 2704 |

This demonstrates actual audit work on the current typed map, not native
physical execution or an end-to-end search improvement. Root proof
independent certificate passed; relaxed results remain hypotheses.

## Fresh cost panel

75 graph instances ×2 search budgets ×9 operators = **1,350** rows.
Old/new agree on all valid results: 686 complete searches, 514 search
budget cutoffs, 150 output-limit cutoffs retained. Every measured audit
fits new safe reserve and exact required cap; one less refuses. All
root independent proofs reproduced (**87/150**). No exact completeness
reinterpretation. Stochastic graph seeds fresh; structured label
permutations are ordering robustness, not independent topology diversity.

| Method | Actual audit work sum | Safe shape sum | Old shape sum | Actual below old /150 | Safe below old /150 |
|---|---:|---:|---:|---:|---:|
| Direct clique | 40,545 | 141,630 | 2,645,190 | 150 | 150 |
| Hybrid | 43,502 | 144,330 | 2,645,190 | 150 | 150 |
| Root cert | 137,443 | 408,240 | 2,645,190 | 136 | 120 |
| k-plex | 57,275 | 253,380 | 2,645,190 | 144 | 120 |
| Pruned k-plex | 63,826 | 256,080 | 2,645,190 | 144 | 120 |
| QC | 49,470 | 1,279,860 | 2,645,190 | 150 | 150 |
| Pruned QC | 72,632 | 1,282,560 | 2,645,190 | 150 | 120 |
| Maximal enum | 186,964 | 2,494,590 | 42,323,040 | 150 | 150 |
| Component enum | 263,931 | 2,637,990 | 42,323,040 | 150 | 150 |
| **All** | **915,588** | **8,898,660** | **103,162,410** | **1324/1350** | **1230/1350** |

The previous values are the declared conservative menu reservation,
not measured prior operations. On this panel measured audit cost is
99.11% below the old reserve in aggregate; new **safe reservation**
91.37% below old. This is potential logical-budget headroom, not
99% CPU acceleration. No guarantee that new meter/reserve is smaller
for every shape: all 26 worse/equal actual audit cases at n6; safe reserve
also worse/equal on 120 n6 cases (root proof, relaxed wrappers/k-plex).
At n≥16 all 1080/1080 actual and safe reserve lower than old in this panel.
Small n still needs explicit accounting rather than silently pretending
a universal gain.

With audit limited to old reserve/4, **1074/1350** verified, 276 refused;
at old/16 **742/1350** verified, 608 refused. No incomplete audit became
accepted. At n6 only60/270 and6/270 respectively verified, so aggressive
arbitrary allocation causes real refusal. At n128 all270/270 verified
even at1/16. Wall timings measured observationally, not native speed
claims; new audit median .01674 ms vs old .01852 ms overall, but direct
clique and some QC auditing slower in observed process.

## Integration guidance

Replace shape-only witness audit with explicit metered audit. For guaranteed
space, use new safe shape reserve when it fits, then charge actual spent
audit units (do not double-charge reserved and spent). Otherwise choose
a prospective solver/audit partition and refuse if the bound is too
small for full verification. Do not retry on held outcome to hide a
failed audit, do not claim a result from a partial witness inventory.
If using post-search remainder, pin original solver-budget argument
as well as actual solver work and audit cap separately. Immutable
qualified graph is still mandatory. Pair-classification/build work
remains independent; reducing graph-build reserve requires separately
metering actual compatible/forbidden adjacency construction rather than
bypassing the validated constructor. No full menu end-to-end improvement
claimed until root integrates and tests equal total budgets.

Artifacts: `budget_audit.py`, `test_budget_audit.py`,
`benchmark_budget_audit.py`, `BUDGET_AUDIT_PROTOCOL.md`,
`BUDGET_AUDIT_BENCHMARK.json`. All previous phase modules unchanged.
