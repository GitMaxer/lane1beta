# GOA-YELLOW: typed right-linear recursive product automaton

## Exact admitted grammar

This research operator generalizes the previous narrow mutual-SCC reachability optimization to a complete, explicitly authorized current HKB declaration catalog with multiple nonterminals, alternatives and heterogeneous typed domains. A nonterminal is any relevant role produced by a supplied law. Every law in the entire relevant dependency closure must have one of the forms:

- `h ← p₁,…,pₖ,m`, where all prefix roles `pᵢ` are extensional and `m` is the only intensional role, last in the ordered body (prefix can be empty, an epsilon automaton transition);
- `h ← p₁,…,pₖ`, an extensional accepting path.

All body/head roles are required to be set-valued and actual HKB type composition is checked. An actual observed functional guard may enable a production only when its exact current observed value matches. Missing guard remains open-world and is explicitly recorded; contradictory observed guard refuses. A law producing a guard does not implicitly activate it. Every authorized relevant competing production is preserved. A left-linear/nonlinear intensional body, functional derived role, functional path role, stale relevant law, or no intensional query refuses/ineligible rather than being silently reinterpreted. HKB's own `Law` disallows direct same-head recursion; mutual and multi-role positive cycles are supported.

## Product automaton semantics and ranked proof

Each grounded product state is `(subject, nonterminal-role)`. Independent observed HKB row values for that role are accepting seeds. Each enabled terminal production contributes the endpoint set of its actual extensional ordered path. Each enabled recursive production contributes a transition from `(a,h)` to `(b,m)` for every actually observed prefix endpoint b. Product traversal starts at the query state, follows all valid transitions and retains one rooted predecessor link per distinct reached product state. The answer equals the union of all accepting seed values reachable from the root, under these positive, fixed observed-guard semantics. No accepting seed means no derived fact even around a cyclic product graph.

A predecessor link stores production ID, the actual ordered observed prefix hops with complete matching source/version/scope receipts, any observed guard receipt, and strictly increasing depth. Each result value retains one terminal state and either its actual direct observation receipts or an explicit terminal production path. The output rank is terminal depth + 0 (observed terminal) or +1 (terminal law). Observed direct root values always retain observed status. Bounded `expand_regular_witness` reconstructs a single ordered law/leaf witness after current verification; every conditional law has strictly lower-rank children, with guard separate. A compact predecessor tree avoids propagating every accepting value through all upstream states; this is intentionally existential proof, not an all-derivations source-independence or HKB support certificate.

The independent verifier checks all reported product links are rooted, exact, typed, guarded and currently observed, then checks closure by independently computing every enabled production's endpoint set on all reported reachable product states. Every recursive successor must occur in the tree. Every accepting seed endpoint must occur in the exact output union, with exact observed-vs-derived status. In a finite positive graph, rooted path witnesses prove reachability soundness, and a transition-closed rooted state set proves completeness. The verifier never repeats recursive value propagation or trusts the producer's path list as an enumeration of all successors. Mandatory current HKB slot closure and exact source receipts remain independent. Missing guards are checked against the exact closed state set. `certified_regular_read` pools read+independent verification under the same total logical-work cap; incomplete/refused results expose no certified value or tree. All work remains bounded, query-local, disposable and read-only; no HKB global graph scan, write or persistent cache.

The inspiration is classical product-automaton evaluation of regular path queries (e.g. [Output-Sensitive Evaluation of Regular Path Queries, 2024](https://arxiv.org/abs/2412.07729), [Solving Regular Path Queries, MPC 2002](https://www3.cs.stonybrook.edu/~liu/papers/RegPathQ-MPC02.pdf)). GOA's particular language includes typed relation declarations, observed accepting facts and observed functional guards; it is not an all-pairs arbitrary regular-expression engine, general recursive Datalog, simple-path enumeration, or cross-generation differential computation.

## Qualification and retained negative

Actual HKB Ultimate source pinned Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 7 actual-HKB pytest groups pass, with 40 additional mixed random fixture checks inside a test, epsilon cycles without seeds, remote observations, observed-only guards (including a derived guard that must not activate), competing production inclusion, left/nonlinear/functional/stale negatives, forged prefix receipts, omitted product state/output, stale revisions, every lower integer combined cap, and expansion limits.

240 fresh random mixed actual-HKB fixtures with 1–3 entity types and 2–5 nonterminal roles, random alternative productions, extensional prefix lengths zero to three, observed guard states, direct seeds and corroborated source rows: both generic strong delta and regular automaton independent full certification match all 240 global synchronous finite closure oracle results. Independently checked 376 expanded ordered witnesses, zero errors. **Negative:** these small queries are usually cheaper in the generic engine; median regular/generic pooled work is 1.064×, 155/240 slower, 85 faster (range 0.382–1.168×). Do not default-enable this operator for all applicable queries.

50 fresh scaling fixtures: 12–144 subject nodes, 2/3 mixed typed nonterminals, chain/cycle/branch/dense/guarded graphs, same actual HKB and identical pooled read+independent-certificate work caps:

| Total logical units | Product automaton | General delta |
|---:|---:|---:|
| 1,024 | 0 | 0 |
| 4,096 | 17 | 3 |
| 16,384 | 43 | 18 |
| 65,536 | 50 | 28 |
| 262,144 | 50 | 40 |
| 1,000,000 | 50 | 47 |

144-subject 2-role chain: 11,356 vs 218,677 (19.3× less logical work). Three-role chain: 18,483 vs 307,104 (16.6×); compact entries 288 vs 10,727 generic proof nodes (counts are not bytes). Guarded three-role 144: 20,639 vs 369,390 (17.9×). Dense three-role 144: regular 53,046, generic hits 1M work cap; dense two-role generic closure state limit, regular 19,159. All completed results match independent oracle, and no incomplete certified output appears. Seven deliberately unsupported grammar/conflict families produce no qualified result. These are synthetic actual-HKB Map fixtures and logical work, not physical organism or elapsed runtime acceleration.

The earlier **narrow exact linear mutual grammar** remains stronger when eligible. Additional paired right-chain comparison (identical full certificate): at 144 nodes, narrow 6,838, regular 12,742, generic 378,707 logical units; narrow also wins 12/48/96. Therefore a future selector should preserve direct/acyclic/simple generic paths, exact narrow grammar specialization, use regular product only for appropriate right-linear grammar and likely substantial propagation, otherwise retain generic positive recursion. No routing policy is qualified by this benchmark alone.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_regular_recursive.py
python -m goa_yellow.benchmark_regular_recursive --hkb-core /authorized/core.py --out REGULAR_RECURSIVE_RESULTS.json
```

No HKB writes, no second memory, no native activation; all proof results remain conditional unless independently observed and no physical execution permission is conveyed.
