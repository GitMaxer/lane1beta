# GOA-YELLOW · exact charged validating constructor selector

## Policy and mathematical guarantee

Separate opt-in selector after unchanged precharged classified receipt,
explicit edge, or supplied immutable mask ingestion. Actual positive and
forbidden directed count d plus graph width n already known. Original
validating constructor has declared charge O. Transpose's fixed full
charge T includes 12 scalar schedule preflight; actual validation charge
V=T−12. New selector charges F=28 scalar **before** calculating both
formulas, weighting word width, and comparing. The transpose schedule
preflight is paid once inside F. Choose original on tie, otherwise min(O,V).
Run exactly that fully validating constructor; no second validation or
fallback if malformed. If selector or chosen constructor cannot fit
remaining budget, refuse with no graph.

For every valid common ingestion cost I:

    selected work = I + 28 + min(O, V)
                  = independently calculated charged offline oracle
                  ≤ min(I+O, I+T) + 28.

This is a deterministic declared accounting identity and bound, not a
claim that it predicts wall time or hardware instructions. Per-case best
fixed constructor will normally beat selector by the unavoidable route
fee. Aggregate savings arise from choosing different fixed constructors
on different inputs, not from making validation weaker. All original
immutable graph invariants enforced. Actual HKB closure, source and pair
classification stay independently required; no semantic promotion,
hidden mask assembly, or native/physiological claim.

API: `build_selected_from_pair_receipts`,
`build_selected_from_explicit_pairs`, `build_selected_from_masks`.
`SelectedBuildReceipt` exposes original builder result and `ok`,
`graph`, `work`, `constructor_work`, `selector_work`, chosen
constructor and both validation charges. Use result only when `ok`
and current HKB provenance separately qualified. Constructor work
excludes selector fee; full work includes it exactly once.

## Qualification

Locked protocol SHA256
`28fd65023230659bdfa2d66beb5ea5f5251e18d28fac8224bddb5fc4ce1cd1e5`.
**5/5 new test groups; 52/52 full frozen operator/audit/builder suite**.
All 761 simple three-state undirected graphs n=0..4, random sparse/
dense/forbidden-heavy up to512, original field parity, exact charged
offline identity and best-fixed+fee bound, fee and chosen-constructor
budget boundaries. Malformed input refuses before selector; even-count
asymmetric mask invalidity refused by each respective constructor.
No second constructor invoked after selected refusal.

New actual pinned HKB typed Map implementation (root reference SHA256
`68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`),
three authored fixtures: sparse cross-source distinct-subject 10
observations (0 positive/0 forbidden), dense same-source common-subject
nonfunctional 24 (276 positive), functional distinct values 24
(276 forbidden). Foreign other-scope observation refused upstream;
exact original masks reproduced, original HKB versions preserved.
Actual classifier work55/300/300 respectively, accounted separately.

| Actual fixture, explicit pairs | Original fixed | Transpose fixed | Selector | Route |
|---|---:|---:|---:|---|
| Sparse n10 | 302 | 1768 | 330 | original |
| Dense n24 | 10,354 | 9,384 | 9,400 | transpose |
| Forbidden n24 | 10,354 | 9,384 | 9,400 | transpose |

The selector knowingly adds 28/16/16 units over the per-case best fixed
constructor. All actual fixtures are typed HKB execution, not SNN/native
readout or a production dataset.

## Fresh mixed-workload comparison

144 graphs ×3 ingestion routes = **432 paired rows**, 1,296 measured
builders and 3,888 builder calls including exact cap and one-less cutoff.
Every valid graph matched both fixed constructors and exact charged
offline oracle: **zero gap in all 432 rows**. 36 additional fresh even-
count asymmetric cases (21 chose original,15 transpose), all fixed and
selected constructors refused; one-less validation budget gave
budget-exhausted with no graph. Threshold-below/above graph occupancy
selected mathematically from cost formulas, not by inspecting observed
performance; clipped to graph pair cap where crossover unreachable.

| Ingestion | Original fixed work | Transpose fixed work | Selected work | Reduction vs strongest fixed |
|---|---:|---:|---:|---:|
| Closed pair receipts | 223,842,903 | 122,993,113 | **122,914,308** | 0.0641% |
| Explicit classified pairs | 195,680,167 | 94,830,377 | **94,751,572** | 0.0831% |
| Already supplied direct masks | 112,079,054 | 11,229,264 | **11,150,459** | 0.7018% |

Strongest fixed here is transpose. Selector saves78,805 units per route,
even including fees; unchanged classification included separately in
JSON. Selector chooses original59/144 and transpose85/144 instances.
Better than original fixed66/144, better than transpose fixed44/144
per-case; not better than *per-case* best fixed (fee). Actual excess
over per-case best fixed:16 units on81 instances,18 on4,28 on59;
max28 exactly as theorem. Total selector fee4,032 per route. Observational
median direct mask time old.30039/transpose.19162/selected.20103 ms,
not wall speedup versus strongest fixed.

| Family | Original selections /24 | Transpose selections /24 |
|---|---:|---:|
| Sparse |18|6|
| Dense |4|20|
| Forbidden-heavy |3|21|
| Functional |7|17|
| Threshold below |24|0|
| Threshold above |3|21|

Missing crossover on 3 threshold-above cases is expected clipped shape,
not routing error. Sparse selector protects against expensive padding;
dense/forbidden mostly select transpose. No post-hoc density threshold
or parameter tuning. Aggregate improvements are small versus strongest
fixed because large dense graphs dominate work and already favor
transpose; principal benefit is the guaranteed per-case overhead bound
and safe selection across mixed shapes. The selected direct-mask route
does not claim avoided earlier mask assembly.

## Decision

**Locked primary gate passed:** exact offline charged identity on all
valid cases, zero invalid graphs accepted, strictly smaller aggregate
work than strongest fixed in each of the three mixed-ingestion panels.
Recommend opt-in deterministic constructor policy where granular
precharged graph validation is employed. No runtime default or blanket
CPU/native acceleration claim. This policy does not repair earlier
comparison in which granular constructor accounting exceeded historical
broad 3n+4*pairs reserve, especially for small graphs; current result
compares identical granular fully validating schedules. Root should
retain prior simple constructor path where existing interface/accounting
constraints require it and independently test any menu integration
under same pooled total budget.

Artifacts: `constructor_selector.py`, `test_constructor_selector.py`,
`benchmark_constructor_selector.py`, `SELECTOR_PROTOCOL.md`,
`SELECTOR_BENCHMARK.json`. Earlier builder, base and transpose classes
unchanged.
