# GOA-YELLOW: bounded external disambiguation question planner

## Scope and objective

This research operator consumes independently certified complete local HKB repair cylinders or a complete explicit caller-conditioned perspective. It independently revalidates the entire current input certificate (exact current catalog, scopes, source receipts, complete repair partition; for a perspective, exact caller hypothesis resolution) before planning. Stale, incomplete, unverified or empty-admissible input emits no questions. Fixed perspective choices are excluded. Candidates are **only** actually observed conflicting functional slots in that certified local demand scope; every question exposes exactly the current observed logical value alternatives and all actual same-value source receipts. No new answer is invented, no source is ranked, no source probability, no automatic contact or external observation, no HKB write/native permission. If later external evidence supplies a new value not in these alternatives, a new authoritative HKB revision and fresh qualification are needed.

An outcome signature is the exact set of conditional endpoints in one repair, or unknown, or unresolved derived functional clash (with actual clash slot/values). A stable outcome signature does not establish a unique endpoint or a factual answer; unresolved clashes remain unresolved. The objective is lexicographic:

1. Minimize the **worst-case number of distinct remaining repair-outcome signatures** across actual answer branches.
2. Minimize the structural assignment-count-weighted residual outcome count.
3. Minimize the structural assignment-count-weighted number of questions.

Structural weights count complete admissible local repair assignments uniformly, not empirical truth likelihood. A cylinder with an unqueried slot can split across all its actual values while keeping the same outcome. For a compatible cylinder, residual weight after asked slots = original cylinder multiplicity divided by the product of cardinalities of asked slots not specified in that cylinder. All integer counts exact; every actual answer branch nonempty because admissible local observed choices are fully partitioned. A question may have zero immediate outcome-count reduction yet enable a better second question (correlation/XOR); exact search considers this. A stop node is always permitted; if no bounded question improves the objective, no question is recommended.

## Algorithms and independent checks

Current compatible cylinder masks and actual slot/answer masks are bitsets with word-scale logical work charges. Exact dynamic programming over `(compatible cylinders, asked slots, remaining question depth)` compares all actual free-slot questions and stop, with safe minimax incumbent pruning. Three strong adaptive greedy controls: immediate minimax/structural residual, Shannon-information ranking over uniform structural assignment counts (heuristic only, not truth probability), and current slot mention degree. All use the same exact realized residual score, current input and pooled cap. Input re-verification and all planning/materialization are counted; prior source issuance is reported separately (already-completed input). All work/state/depth/slot/case/output caps explicit. An incomplete exact/greedy computation emits no partial plan, no optimum or invariance claim.

Independent `verify_question_plan` directly filters case assignments (not producer masks), recomputes every actual answer branch, full structural counts, exact outcome signatures and objective bottom-up, rejects invented/omitted answers/repeated or forged slots, wrong sizes/scores, stale inputs, and checks tree reachability. Optional small exhaustive verification compares decision tree optimum. No factual or external action authority conveyed.

### Exact capacity shortcut

For remaining depth d and maximum actual answer arity C among available slots, any adaptive tree has at most L=C^d leaves. If N distinct outcomes satisfies N=B·L and a valid greedy tree reaches worst residual B, every one of L leaves is necessary, each contains exactly B distinct outcomes and their outcome sets must be disjoint; otherwise cannot cover N. All leaves have depth d (a shallower leaf reduces maximum leaf count). Hence weighted residual is exactly B·total structural assignments and weighted questions exactly d·total. All three objective coordinates are provably globally optimal, without assumptions about equal outcome frequency or truth probability. `exact_capacity` only uses this bound when the actual tree attains **all** exact score coordinates; otherwise falls back to original exhaustive DP under remaining cap. Independent verifier checks actual tree and capacity arithmetic. Ordinary exact remains separate.

## Actual HKB qualification

Pinned actual HKB Ultimate source Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 6 actual pytest groups pass, covering two-question XOR/multiplexer, derived conflict and unknown, stable conditional invariant no question, scoped perspective fixed-slot exclusion, invented/omitted branch and wrong score, stale/unverified input, every lower integer pooled cap, exact capacity proof and impossible-forged-bound fallback.

122 fresh actual-HKB programs (80 random, 18 conditional multiplexers, 24 correlated decision fixtures), 66 with meaningful repair ambiguity. Both exhaustive DP and optional capacity planner match independent brute force full-assignment decision-tree optimum on all122 each (244 checks). 610 independent exact plan evaluations (5 planners ×122), zero mismatches; 8 additional exact caller-conditioned perspective cases matched exhaustive optimum. The exact planner beats greedy information in18/122 objective tuples (17 strictly better worst-case), immediate minimax in7/122 (2 worst-case), slot degree in3/122 (3 worst-case), never worse in objective. Example multiplexer: ask guard first (no immediate outcome reduction), then relevant choice; worst residual1 vs information greedy's2, structural weighted residual8 vs12, same weighted question count16. This is hypothetical outcome resolution, not confirmation of a reliable source.

**Important negative:** independent outcome axes (no strategic correlation) give greedy and exact the same optimum; exhaustive search overhead grows. On 8 independent binary slots (256 complete structural assignments, depth3), all score `(32 worst,8192 weighted,768 weighted questions)`. Exhaustive exact costs366,493, immediate greedy177,245. Capacity certificate proves same optimum at177,254. Actual pooled cap counts on 6 scale cases (includes current repair certificate re-verification):

| Total units | Exhaustive exact | Capacity exact | Greedy minimax | Greedy information | Slot degree |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 1 | 1 | 1 | 1 |
| 16,384 | 3 | 3 | 3 | 3 | 3 |
| 65,536 | 4 | 5 | 5 | 5 | 4 |
| 262,144 | 5 | 6 | 6 | 6 | 6 |
| 1,000,000 | 6 | 6 | 6 | 6 | 6 |

34 fresh capacity-transfer cases (binary/ternary/mixed arity, multiplexers, four-outcome XOR+independent-bit requiring >2 questions, random decision programs): all exact, 34 independent optimality checks on capacity planner. Eight actual shortcuts, median .912× exhaustive; all-case median1.0015× due failed-bound fallback overhead, no universal speedup. Four XOR-plus counterexamples (N=4, depth2 capacity bound1 unachievable) correctly fall back to exhaustive and prove worst2, not false optimum. Equal pooled cap counts unchanged exact/capacity in this smaller held family. No hidden probabilistic inference.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_repair_questions.py
python -m goa_yellow.benchmark_repair_questions --hkb-core /authorized/core.py --out REPAIR_QUESTIONS_RESULTS.json
python -m goa_yellow.benchmark_question_capacity_transfer --hkb-core /authorized/core.py --out QUESTION_CAPACITY_TRANSFER_RESULTS.json
```

All metrics are synthetic actual HKB fixtures and deterministic logical-work receipts; not physical energy/native performance. No action outside query-local diagnostic plan. External verification, any newly acquired observation, and HKB revision remain separate user/owner-authorized tasks. Keep greedy as strong cheap control, exact/capacity optional for bounded outcome disambiguation; no learned or default runtime policy qualified.
