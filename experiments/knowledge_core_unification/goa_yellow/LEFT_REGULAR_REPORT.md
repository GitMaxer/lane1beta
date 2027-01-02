# GOA-YELLOW: typed left-linear fixed-root product reasoning

## Exact grammar and authority

An independent research operator complementary to the earlier right-linear product automaton. Complete caller-authorized actual HKB catalog is independently issued/current-checked; all relevant declarations, including inactive competitors, must meet the typed grammar:

- `h ← m,p₁,…,pₖ`, where `m` is the only intensional role, **first** in the ordered body, followed by zero–three extensional roles;
- `h ← p₁,…,pₖ`, a terminal extensional path.

Each relevant nonterminal has the same source domain as the original query subject; target types may differ. All body/head roles are set-valued. Observed functional guards are assessed **only at the original root subject**, not at later path vertices. Missing guard stays open-world, conflicting observed guard refuses, and derived guard facts do not activate. Mixed left/right, nonlinear, functional derived/path roles or stale relevant declarations are never silently simplified. All enabled terminal alternatives and observed direct relation values are preserved.

## Fixed-root product semantics

First determine the active nonterminal dependency closure from the query role through every observed-enabled leftmost body role. This is purely a declaration-index traversal; no reverse graph index or global HKB fact scan. For each demanded nonterminal `h`, actual current observed `h(root, v)` and enabled terminal extensional path endpoints are seeds. Product state `(h,v)` means the root has a witnessed value v under h. For each active production `h←m,suffix`, a reached product state `(m,u)` yields `(h,v)` for every actually observed typed suffix path u→v. The finite least fixed point is exactly the product states reachable from actual seeds. A cycle without seeds derives nothing.

The witness forest stores one parent product state plus ordered suffix receipts and production identifier, or an observed or terminal seed. Direct observed claims are inserted before any derived seed and retain observed status; root rank is 0 for actual observation, 1 for extensional terminal law, then +1 per witnessed production. A bounded diagnostic expansion reconstructs the explicit ordered rule chain and source/guard receipts for one selected output. The certificate independently checks rooted rank/actual receipts, recomputes active role closure, all observed and terminal seeds, closure under **every** enabled production, and exact query output set/status. Soundness follows by rank induction and completeness by the rooted seed-containing closed state set. No source-support claim, HKB write or native execution.

## Suffix merging ablations: important negative and final improvement

Plain left product evaluates the suffix independently per reached lead value. This improves sparse cases but was slower on dense 3-role graphs due to repeated suffix joins. Two failed optimizations were retained as evidence:

- Optional per-product-state shared-prefix cache (`shared_suffix=True`): exact but median 1.019× plain on 240 small cases, 173 slower and only six faster; no pooled cap advantage. Dense144 3-role 59,163 vs 59,178 plain, still worse than generic 45,203. Diagnostic only, default off.
- Initial global FIFO continuation agenda: exact but median 1.173× plain over scale, lower 4K/16K cap completions (25/47 vs 27/48); dense improved, sparse queue overhead unacceptable. Historical metrics retained in `LEFT_REGULAR_GLOBAL_AGENDA_RESULTS.json`.

Final optional `global_suffix=True` merges **intermediate** continuations `(production ID, suffix position, current endpoint)` across distinct lead values at the fixed root. Since guards, declarations and subsequent extensional relations are fixed, the future endpoint set is independent of the earlier prefix value. A bounded depth≤3 DFS retains one actual grounded lead/path per intermediate state; initial and final product endpoints are already deduplicated and require no extra agenda. Independent acceptance does not reuse this DFS or its witness state: it unions all final grounded lead values per active production, independently propagates the actual extensional suffix once in deterministic insertion order, and demands all resulting head endpoints. Relational composition distributes over set union; ranked witnesses prove soundness, this full union closure proves completeness. No claim about all alternative witness derivations or independent source support.

## Actual HKB qualification

Pinned actual HKB Ultimate source Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 9 actual-HKB pytest groups for left operator, including 40 additional mixed fixtures; fixed-root isolation, inactive guard dependency, competing terminal, negative mixed orientation, rank/path/receipt tampering, omission, strict integer cap and bounded expansion. 240 fresh random mixed target-type fixtures: plain/local-share/global variants and strong generic delta all match independent global synchronous finite closure. 411 explicit ordered plain witness expansions independently checked, additional global and local expansion checks in tests. No unsafe output.

Small random negative: plain/generic median 1.007×, 128/240 slower; global/generic median .994×, 115 slower; not a universal or simple-query acceleration. Final global vs plain: median .996×, 172 faster, 68 ties, zero slower in this panel.

50 fresh scaling fixtures, 12–144 subject nodes, 2/3 mixed target types, chain/cycle/branch/dense/guarded, identical actual pooled read+certificate budgets:

| Total logical units | Plain left | Local cache | Global merge | Generic delta |
|---:|---:|---:|---:|---:|
| 1,024 | 5 | 5 | 5 | 0 |
| 4,096 | 27 | 27 | 29 | 18 |
| 16,384 | 48 | 48 | 49 | 43 |
| 65,536 | 50 | 50 | 50 | 50 |
| 262,144 | 50 | 50 | 50 | 50 |
| 1,000,000 | 50 | 50 | 50 | 50 |

144 mixed 3-role chain global 9,201 vs generic 22,534 (2.45×); guarded global 9,621 vs 21,567 (2.24×). Dense3 144 global 29,117 vs plain 59,178 and generic 45,203 (1.55× lower than generic); 789 redundant intermediate continuation endpoints suppressed. 144 2-role dense global 14,871 vs generic 24,677. Earlier narrow exact linear grammar remains stronger where eligible: left144 narrow 4,686 vs global 6,869 vs generic 14,747. Always keep narrow, simple generic and right-linear separate.

**Prospective transfer after final algorithm freeze:** 54 new randomized typed cyclic graph fixtures (2/3/4 nonterms, sparse .015/mixed .07/dense .18 extra-edge density, independent vertex permutation and seeds/guards), all 162 full certified method results exact against actual-HKB independent oracle. Global beats plain **54/54**, median .911×. Four-role dense group median .533× plain and .755× generic; three-role dense .639× plain and .696× generic. Actual pooled caps 4K/16K/65K/262K: global 20/49/54/54, plain 19/45/52/54, generic 11/44/54/54. These are logical work and synthetic actual-HKB fixtures, not biological or elapsed runtime acceleration. No routing policy qualified by results alone.

## Detached epoch-revision challenges

Separate `benchmark_recursive_revision.py` and actual pytest group: 12 actual detached HKB revisions (left/right × delete last authoritative grounding of a legal cycle, delete one independent grounding, add competing current head observation while old rows unchanged, add conflicting guard, add extensional edge, remove one corroborating edge source). Generic and specialized cold exact control = 24 comparisons. Both cyclic old conditional outputs become unknown after last base removed; alternate independent grounding remains valid; additions require expanded output or refusal; old receipt subsets no longer establish completeness. All 24 old certificates fail current pin and all 24 deliberately rehashed/re-pinned old witnesses with updated generation receipts fail independent current verification. Actual cold + certificate + caller pin work and failed revalidation work recorded. No warm recursive facts reused across generations; revisions synthetic detached fixtures only.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_left_regular.py goa_yellow/test_recursive_revision.py
python -m goa_yellow.benchmark_left_regular --hkb-core /authorized/core.py --out LEFT_REGULAR_RESULTS.json
python -m goa_yellow.benchmark_left_global_transfer --hkb-core /authorized/core.py --out LEFT_GLOBAL_TRANSFER_RESULTS.json
python -m goa_yellow.benchmark_recursive_revision --hkb-core /authorized/core.py --out RECURSIVE_REVISION_RESULTS.json
```

All caps are explicit and independently metered. No partial certified value is emitted. All caches/continuation states are query-local and transient, HKB is sole authoritative memory, no persistent graph, no global HKB reverse index, no native activation or permission.
