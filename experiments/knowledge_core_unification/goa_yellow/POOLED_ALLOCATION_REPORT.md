# GOA-YELLOW GY02 — pooled phase-budget allocation

## Mechanism and scope

This experiment uses the supplied pooled-stage implementation, real pinned HKB
U15 Map/lookup/read, existing bounded graph extractor, independent live closure
verification, and existing proof operator. No path-plan extractor was assumed
or invented. Exact source SHA-256s are in `pooled_allocation_metrics.json`,
including pooled pipeline `af189558...`, extractor `fbf8af39...`, proof
operator `0826d7fb...`. Those are the root's tested pooled source snapshot;
future targeted implementations must receive distinct qualification.

For outer stage cap (C), choose prospective cumulative extraction boundary
(E=lflooralpha Cfloor) and extraction-plus-verification boundary
(V=lflooreta Cfloor), (0le Ele Vle C). If (e) is actual
extraction work, verification receives (V-e); if (v) is actual verification
work, proof receives (C-e-v). Each operator meters its own work before
execution:
[
ele E,quad e+vle V,quad e+v+ple C.
]
Verification failure retains charged work and executes no proof. Unused
earlier-phase capacity flows prospectively to the next phase; no budget
extension, no global knowledge store. The one-third choice preserves exact
root rounding (E=lfloor C/3floor, V=2lfloor C/3floor).

The custom allocation stage is byte-level dataclass-equivalent to the supplied
one-third pooled stage on **256/256** real FIT calls (stage and view). All
policy arms execute an identical common FAST direct probe capped at 90 before
reasoning on a declared law. A raw direct observation remains provisional
when a law audit is required. Direct-only requests never graph-escalate.

## Protocol

64 FIT, 64 residual CAL, 64 independent gate, 72 held synthetic actual-HKB
owners. Four disjoint owner groups per split; held templates novel
(reconvergent paths, large branches, functional conflicts, inactive guards,
multiple overlapping laws, corroborating source receipts and head mismatch).
Caps fixed at 96/192/384/768/1536 across every paired query. Twelve prospective
allocation pairs, including one-third, verification-heavy, extraction-heavy,
and full waterfall. Static typed-depth sequences and single DEEP controls
share the same full cap. Data-driven ridge estimates use actual exact
HKB-verifier correctness and metered work from query shape, requested role
count/depth, already measured direct/previous stage slot rows, edges and
diagnostics, and remaining budget. No model feature accesses unseen HKB
answers or the independent oracle. Robust variant uses empirical residual
bounds and waterfall fallback. FIT/CAL collected 3,912/3,840 actual allocation
feedback rows from 3,976/3,904 stage calls, 415,033/438,482 work units; 36
mode/allocation models.

Admission remains the same stringent paired gate: no unsafe/cap violation,
no aggregate or per-owner quality deficit versus strongest static baseline,
and normalized utility gain ≥.005. Selection occurs before held evaluation.
Work is metered logical extraction+verification+proof operations, not wall
time, physical simulation ticks, energy, or ATP. Source index construction is
upstream HKB preparation, not duplicated/charged per query.

## Results

Gate comparison:

| Policy | Correct/64 | Total work | Utility |
|---|---:|---:|---:|
| one-third depth | 42 | 9,355 | .614525 |
| one-third DEEP | 42 | 9,307 | .615307 |
| fixed E=.35,V=.90 depth | 44 | 10,365 | .636752 |
| **fixed E=.50,V=.85 depth** | **44** | **10,104** | **.639902** |
| waterfall depth | 44 | 10,411 | .636443 |
| fitted mean depth | 43 | 9,865 | .627068 |
| fitted mean DEEP | 43 | 9,843 | .627426 |
| robust depth/DEEP | 44 | 10,411 | .636443 |

All four learned policies **refused**. The means lose a correct answer in one
owner group; robust policies equal waterfall and do not beat the strongest
static utility. Gate chooses fixed E=.50,V=.85 depth, not a learned router.

Novel held:

| Policy | Correct/72 | Total work | Utility |
|---|---:|---:|---:|
| one-third depth | 39 | 15,012 | .489694 |
| one-third DEEP | 39 | 14,763 | .492117 |
| **gate-selected E=.50,V=.85 depth** | **42** | **16,416** | **.523788** |
| E=.35,V=.90 depth (diagnostic) | 43 | 16,777 | .535366 |
| waterfall depth | 42 | 16,969 | .520255 |
| fitted mean DEEP (diagnostic) | 42 | 15,737 | .529295 |
| fitted mean depth (diagnostic) | 42 | 15,936 | .527982 |
| robust depth/DEEP (diagnostic) | 42 | 16,969 | .520255 |

All arms zero unsafe positive/complete-absence claims, zero total and
cumulative-boundary violations, no direct-only escalation; common direct work
identical (944 gate, 1,332 held). Static allocation choice improves exact
answers by +2 gate and +3 held relative to one-third, with +749/+1,404 work.
This is a constrained quality-cost tradeoff, not a latency or energy speedup.
The held-better E=.35,V=.90 is **not** retrospectively selected.

Failure localization: gate view-verification work-budget refusals fall from 22
(one-third depth) to 18 (selected) and 3 (E=.35,V=.90), but narrow extraction
and/or insufficient proof capacity then become limiting. On held, corresponding
counts 36→29→16, while explicit proof-budget exhaustion is 0→3→11. Waterfall
can overcommit extraction and starve validation/proof (11 held
verification-budget-or-malformed-view refusals). At caps 192/384/768 the
selected static earns one additional exact response each; no difference at 96
or 1536.

## Hindsight grid ceiling, not a deployable policy

Over every tested single post-FAST mode/allocation pair with the same full cap:
FIT 45/64, residual CAL 50/64, gate 44/64, held 47/72. The held oracle
actually executes 2,376 stages at 371,959 work units and has zero unsafe
attempts; its 11,133 work is a hindsight minimum over successful queries only,
not an achievable policy total. The selected gate-static already reaches gate
ceiling; held leaves five cases of allocation/selection opportunity across
this finite menu. The remaining 25 cases are unresolved even in the tested
menu, not proven impossible outside it.

## Recommendation

The static E=.50,V=.85 allocation is a promising controlled fallback on this
snapshot. Keep it experimental; independently requalify after exact path-plan
extraction changes because phase-cost distributions will change. Do not
promote learned allocation or adjust gates based on held results. The actual
bottleneck is broad role/depth extraction plus closure-verification overhead,
not missing predictive sophistication. A narrower exact path plan may reduce
both phase costs and create genuinely distinct operator choices.

Reproduce with
`GOA_HKB_CORE_PATH=/path/to/pinned/U15/core.py python -m experiments.knowledge_core_unification.goa_yellow.benchmark_pooled_allocation`
against the recorded source pins. Test:
`python -m unittest -v ...test_pooled_allocation`, with pinned external core
for actual-HKB tests (skipped if unavailable): **5/5 passed**. Includes
integer boundary validation, 160 one-third parity/cap cases, 480 actual
allocation-boundary operator comparisons, feature independence from expected
answer/world access, and full cohort admission invariants.
