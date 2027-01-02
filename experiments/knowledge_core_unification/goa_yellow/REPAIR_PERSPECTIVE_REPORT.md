# GOA-YELLOW: explicit repair perspectives and sensitivity

## Scope and epistemic contract

The ordinary local repair analyzer enumerates all admissible observed functional-slot choices. This optional perspective analyzer **conditions** that query-local hypothesis space on explicit caller requirements bound to exactly the current actual HKB catalog/owner/context/generation/scope pin. It does not choose the most reliable source, rank beliefs or make an empirical authority claim. Contrast the rich preference-ordering literature, e.g. [Staworko, Chomicki & Marcinkowski, Prioritized Repairing and Consistent Query Answering in Relational Databases, 2012](https://arxiv.org/abs/0908.0464): here there is no priority model or learned trust; a caller states a testable what-if condition.

Two exact requirements are supported:

- **Typed observed value:** require retention of a specified actual current `(subject,predicate,object)` observation; all matching source receipts are kept. For nonfunctional roles this is a retention check, not an exclusive choice.
- **Named source group within explicitly listed slots:** require all actual observations contributed by that source in each of those specific current closed slots to be retained. No query by source across the whole HKB; empty/global slot scope is refused. No inference of consistency between unspecified slots from source labels alone. In a functional slot, a source observing two distinct objects is **internally contradictory under the hypothesis** and cannot authorize a repair; same-value corroboration is retained. Nonfunctional multiple values are retained normally.

Every explicit slot is actually closed from the current immutable HKB Map even if irrelevant to the query. The full actual observed group alternatives, source/version receipts and exact explicit requirement evidence are returned, not just the requested source or chosen value. A hypothesis may be internally contradictory (`contradictory_source`), mutually incompatible (`empty_hypothesis`), refer to no currently observed source row (`unobserved_source`), or require an unobserved value (`unobserved_value`). These are complete diagnoses of no admissible current repair under the specified requirement, not vacuous invariants or negative claims about a source/value. Stale/invalid/incomplete input refuses or defers. No HKB write, geometry/native execution or empirical source authority.

## Exact conditioned coverage

For each explicit functional slot require its actual observed logical value when conflicting; all same-value rows from every actual source survive in that hypothetical repair. The read-only conditioned analyzer preloads explicit actual slots and initializes the adaptive repair assignment with these fixed choices. All other demanded conflict slots still explore every actual observed choice, with exact repeated-slot correlation across guards, ordered laws and competing paths. The conditional repair universe is the union of explicitly scoped slots plus all conflict slots reached under the given hypothesis. Alternative unconditioned paths may reveal other conflicts; they are not claimed absent. `unconditioned_evaluated=False` explicitly distinguishes the optimized conditioned engine from the full sensitivity baseline.

The result labels only the invariant intersection across **all complete admissible conditioned repair cylinders**, alternatives across that restricted family, or unresolved derived functional clash (suppress invariant). Unknown/missing remains open-world. A zero-admissible resolution has no analysis. Incomplete cap emits no certified invariant, alternatives or proof. Every choice and source retains exact current receipt provenance, and explicit source constraints are not HKB support proofs.

Independent verification first re-resolves the exact caller hypothesis against actual current HKB and compares all constraint evidence, then checks the conditioned case evidence and exact partition. The partition accounts for fixed choices separately from free dimensions, demands all explicit slots even if irrelevant, and checks each leaf's actual dependency set union fixed choices, current guards/typed law closure, exact endpoint sets, and evidence scope. Default unrestricted repair-verifier **rejects** a conditioned analysis unless exact fixed choices and explicit scoped slots are supplied by the independently validated perspective verifier; ordinary CQA semantics/results remain unchanged.

Strong control independently certifies the complete unconditioned repair space using indexed read+partition verification, then filters all compatible cylinders by the explicit resolved fixed choices. Conditions on unrelated explicit slots restrict independent choices, not query outcomes; compatible unconditioned cylinders lacking that key are still legitimate. This baseline retains unconditional conflicts and alternatives separately. Its conditional answer must equal the optimized engine; the raw total assignment count over unconditional union is not the same denominator as the smaller conditioned-demand union. No global repair or source priority inferred.

## Qualification

External actual HKB Ultimate Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 5 actual-HKB pytest groups pass, covering exact group receipts (all same-value observations retained), conditioned invariant vs different unconditional alternatives, contradictory source/empty/unobserved distinctions, explicitly unrelated slot, nonfunctional retention, correlated guards, stale hypothesis pin, forged fixed choices, default unrestricted verifier refusal, and every lower integer pooled cap. Combined baseline repair+perspective 12/12 pytest pass. Additive conditioned fields/method defaults preserve **exact JSON parity** on both complete frozen baseline benchmark panels (190 cases and 24 transfer cases, all original work/results unchanged).

160 fresh small actual-HKB fixtures with independent current hypothesis resolution and exhaustive complete repair oracle, plus independently certified full-enumerate/filter control: 80 admissible, 80 infeasible (11 internally contradictory source, 23 incompatible empty, 23 unobserved source, 23 unobserved value); 44 conditioned invariants, 23 unknown, 7 alternatives, 6 derived-clash hypotheses among admissible. All exact. **Negative:** admissible small median conditioned/filter 1.088×, 64/80 slower; independent hypothesis revalidation overhead may dominate simple problems.

36 scale scenarios (4/6/8 conflicted depths, prefix/suffix/missing/corroborating, explicit source group fixed one/half/all slots). Actual pooled equal read+independent certificate caps:

| Total units | Direct conditioned | Full certified enumerate+filter |
|---:|---:|---:|
| 2,048 | 0 | 0 |
| 8,192 | 21 | 3 |
| 32,768 | 30 | 15 |
| 131,072 | 33 | 27 |
| 524,288 | 36 | 36 |
| 1,000,000 | 36 | 36 |

Depth8 prefix 256 unconditioned repairs: fixing one →128 compatible, direct 158,442 vs filter319,614; fixing four →16 compatible, direct21,776 vs filter320,341 (14.7× lower); fixing all →one compatible, direct4,767 vs filter321,450 (67.4× lower). No incomplete certified result at any cap. Additional 24 fresh correlated competing/guarded/derived-clash two-law fixtures, explicit typed half-choice and observed guard-source requirements: both methods complete and exact all24, median conditioned/filter .156× and all24 conditioned faster. These are actual-HKB synthetic logical operations, not native energy or elapsed performance. No universal default; only explicit what-if hypothesis scope.

All admissible results remain under exact caller hypothesis; ordinary HKB truth and unconditional confidence unchanged. The source group is a test condition, **not** an authority rank or evidence that other sources are false. No global scan, no write, no persistent knowledge copy or native permission.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_repair_reasoning.py goa_yellow/test_repair_perspective.py
python -m goa_yellow.benchmark_repair_perspective --hkb-core /authorized/core.py --out REPAIR_PERSPECTIVE_RESULTS.json
```
