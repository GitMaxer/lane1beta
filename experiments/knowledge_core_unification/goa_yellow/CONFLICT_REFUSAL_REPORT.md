# Local conditional conflict refusal — GOA Yellow

## Contract and mechanism

A conflict refusal is not a positive inference, complete proof, or global HKB
status. It only certifies that a currently closed conflicting functional slot
lies on a permitted head, guard, or active typed path prefix of a pinned law.
The owner, generation, context, scope version and actual law are independently
checked; the complete admitted local slots are checked against the live
immutable HKB Map. Body conflicts require an observed active guard and an
authorized directed prefix. The exact conflicting references and roles are
retained. Missing, stale, truncated, nonfunctional multi-object and irrelevant
reachable slots cannot become conflict certificates. No HKB write is involved.

`conflict_refusal.py` exposes local witness construction, independent witness
validation, and current-owner admission. The optional recurrent
`demand_read_hkb(minimal_conflict=True)` can terminate only after an actual
conflict was encountered, with independent witness construction and mandatory
full current view verification. It returns an explicitly incomplete,
non-executable local conditional refusal. The ordinary full proof route remains
the default; no positive result can skip its full checks.

## Reproduction

Pinned actual HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.
The core is an external dependency, not copied into GOA. Fixtures and outcomes
are detached (no native geometry, chemistry or spiking claims).

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_extract.test_conflict_refusal
python -m goa_extract.benchmark_conflict_refusal --hkb-core /path/to/core.py --json conflict_refusal_metrics.json
```

84 fresh actual Maps across seven strata, 6,468 equal total-work trials, zero
wrong definitive results. 24/24 deliberately reachable but irrelevant conflict
cases and 192/192 tampered certificates rejected. Eight dedicated contract tests
include inactive/missing guards, cross-scope provenance, stale pins, exact
functional closure, directed prefix and cap refusal. All denominators retained.

## Strong controls

Each value is correct definitive results out of 84, not semantic answer
accuracy averaged over successful admission. Coverage includes safely refused
conflict and independently established positive/unknown statuses.

| Total logical cap | strongest full direct path | strongest minimal direct path | interleaved body-first full | interleaved body-first minimal |
|---:|---:|---:|---:|---:|
|128|13|23|12|12|
|256|50|54|13|13|
|512|65|72|74|74|
|1024|80|84|84|84|
|2048|84|84|84|84|
|4096|84|84|84|84|
|100000|84|84|84|84|

At unrestricted cap the median complete logical work for direct path full vs
minimal is 234 vs 215 (-8.1%); both have identical classifications. The
interleaved body-first medians are 326.5 vs 326, so no additional material gain
from the local certificate in this already-short route. Expensive guard + body
conflict at cap512: body-first full and minimal 12/12 versus direct path both
0/12. That is a routing benefit (observable phase/count/hop priority), not
a proof of the minimal certificate's quality advantage. On late guarded
conflicts the opposite held: direct path 12/12 vs body first 2/12 at cap512.

The direct comparator includes both 1/2 and 1/3 extraction budget splits and
uses the strongest outcome at each cap; these are comparator envelopes, not
a learnable routing claim. All controls share the pooled deterministic cap.
The witness mode saves work on conflict-heavy direct/guarded queries but
doesn't always win. Retain as explicit, default-off refusal-only operator;
never substitute for proof/global Map.read or count it as native integration.
