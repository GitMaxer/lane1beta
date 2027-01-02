# GOA-YELLOW: bounded contradiction-aware local repair hypotheses

## Scope and epistemic contract

This research operator is separate from ordinary fail-closed HKB/GOA proof reading. It does not repair or modify HKB. It reads a complete explicitly caller-authorized, current, typed acyclic law closure, then considers hypothetical repairs of **actually observed conflicting functional slots within query demand**. Each such slot chooses exactly one existing logical object, keeping **all** actual same-value source receipts (row IDs, independence-source groups, generation and scope version). Different observations remain in the original HKB. A conflict is not ranked by source count, chemistry, geometric similarity or model preference; no observed value is declared correct. Nonfunctional slots retain all values. A repeated slot in different paths, guards or competing laws uses exactly the same chosen value within a repair.

The local model is inspired by [Arenas, Bertossi & Chomicki, Consistent Query Answers in Inconsistent Databases, PODS 1999](https://marceloarenas.cl/publications/pods99.pdf), [Consistent Query Answering for Primary Keys on Path Queries](https://doi.org/10.1145/3452021.3458334), and finite possible-world repair semantics. It is intentionally **not** global HKB repair, arbitrary integrity-constraint reconciliation, deletion, probabilistic belief, negation, or verified source support. It additionally uses actual HKB typed declared laws and observed-only guards.

An observed missing slot or guard is open-world unknown, not false. Observed functional ambiguity is hypothetically resolved only by explicit branch choice. A derived functional clash (e.g. observed chosen head incompatible with a declared conditional consequence) is **not** silently deleted or discarded as an inadmissible branch; that repair remains unresolved, and any such clash suppresses an invariant claim. Ordinary GOA/HKB fact authority remains unchanged.

## Exact bounded repair enumeration and shared subproblems

The strong baseline enumerates choices lazily: evaluate the acyclic query with a partial assignment; when an actually demanded conflicting slot is unassigned, explore every observed choice and recompute. Complete leaf evaluations can leave other slots unassigned if they are irrelevant to that leaf's demand. These adaptive **repair cylinders** partition the Cartesian product over the union of all discovered conflict slots, not the entire HKB. Each leaf records its choices, multiplicity (number of complete local assignments represented), exact ordered proof DAG or derived-conflict witnesses, observed missing slots, and result set. Every actual slot read is atomic; bounded conflict choices, repair cases, rows, states, proof nodes, values, cache entries/items and work units enforce finite resources. If any demand/repair/cap refuses or is incomplete, no invariant or partial qualified analysis is emitted.

If all complete cylinders finish without derived conflicts, the intersection of positive endpoint sets is labeled **repair-invariant conditional**, and remaining positive endpoints alternatives/hypotheses. An unknown cylinder contributes no endpoint, not a negative fact. Any unresolved derived conflict suppresses the invariant entirely; positive endpoints from other cylinders remain alternative hypotheses only. All outputs have `hkb_support=False`, `write_permitted=False`, `execution_permitted=False`.

Within one immutable snapshot, complete subproblem results can be memoized by the actual set of conflicting slot choices read, not by the full branch assignment. The initial scalar cache scans all prior dependency signatures and regresses as repairs grow. The optional indexed cache groups signatures by exact dependency-key tuple and uses assignment projection as dictionary key; a cache hit requires every actual consumed choice to match. It retains one fully witnessed subresult only, with bounded entries/items, never partial computations, never across queries/generations. The root is not cached in indexed mode (no repeated full root dependency benefit). No correlation is lost by sharing.

## Independent exact repair certificate

First independently re-scan the complete current authorized catalog closure, verify every reported actual slot's complete rows, and verify all observed/conditional DAG nodes against current source receipts, ordered declared law children and observed guards. Compute each proof node's exact conflicting-slot dependency tuple once by child/guard induction; incompatible choices are refused and every leaf/case root must match the same assignment.

Strong complete control replays the full adaptive enumerate-and-recompute analysis without cross-branch cache. Optional `completeness_mode='partition'` instead:

1. Independently reconstruct a disjoint full decision partition from reported cylinders. Every internal branch key must be chosen by every leaf in that subtree; enumerate every actual observed option, reject absent branches, overlaps, or omitted cases. A multiplicity sum alone is insufficient and cannot authorize invariance.
2. Independently evaluate each supplied complete leaf assignment once using set-only typed acyclic closure over already independently verified current closed slots, without the producer's path construction or partial branch-attempt reruns. Separate bounded dependency-projection memo shares only complete endpoint subproblems.
3. Check exact leaf choices actually consumed, endpoint set, derived conflict, missing slots and union of actually demanded slots (reject omitted **and** extraneous slot evidence). Verify final invariant/alternative sets; no inference from a witness hash or count.

`certified_repair_analysis` pools analysis and independent complete certificate work under one cap; no result emitted if either does not finish. Witness-only mode does not certify partition or invariance. The complete result is still conditional local repair analysis, never HKB truth or physical execution permission.

## Qualification

External actual HKB Ultimate source pinned Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`, never vendored. 7 actual-HKB pytest groups pass, including same-slot repeated path correlation, competing laws/guard correlation, all corroborating source rows, missing/unknown, stale fit and cyclic refusal, derived clash retained, forged receipt/cross-repair witness, omission of empty required slot, overlapping cylinders with equal multiplicity total, exact integer total cap, cache-cap fallback. Synthetic fixtures on actual Map API; no actual HKB changes.

190 fresh actual HKB fixtures (180 random +10 adversarial), three read methods (strong static, scalar shared, indexed shared): **570/570** matches to independent exhaustive global-observation repair oracle with bottom-up acyclic closure. Oracle checks exactly one local cylinder matches **every** full actual repair assignment, including unrelated conflict choices. 564 independent current witness+strong complete replay checks and 564 independent partition certificates pass; 6 deliberate stale/cyclic refusals, zero errors. Example: two conflicting observed paths converge to same d → conditional invariant d; distinct d/e → alternatives; missing branch → no invariant; one repair with conflicting derived head → invariant suppressed; primary conflict elsewhere not demanded does not inflate local repair count. No source was privileged.

Small random negative: scalar shared median 1.047× static (169/180 slower), indexed median 1.034× (161/180 slower). Deep scalar cache notably regresses and fails three depth9 read caps; keep static baseline for simple cases. Indexed read depth9 prefix 807,964→327,412 units (2.47× less); branch-missing 125,742→62,929. Branch-missing depth9 covers 512 local assignments with 85 cylinders, no omitted repair. At 524,288 read cap indexed16/16 vs static13/16/scalar13/16, but old independent static replay consumes gains and all three only certify13/16 at 1M total. Preserve these negative ablations.

16 sequential conflict scale cases (3/5/7/9, prefix/suffix/missing/corroborating patterns). Exact pooled read+certificate capacities:

| Total logical units | Static+replay | Scalar+replay | Indexed+replay | Static+partition | Indexed+partition |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 4 | 4 | 4 | 4 | 4 |
| 32,768 | 5 | 5 | 5 | 6 | 8 |
| 131,072 | 9 | 9 | 9 | 9 | 9 |
| 524,288 | 13 | 10 | 13 | 13 | 13 |
| 1,000,000 | 13 | 13 | 13 | 13 | 16 |

Depth9 prefix: 512 repairs, indexed+partition complete total 714,694; static+replay and indexed+replay cannot finish under 1M total. Depth9 missing: indexed+partition 131,428 vs static+replay 264,315 (2.01×), complete conditional outcomes. All cap failures withhold result.

**Prospective transfer after final algorithm design:** 24 fresh correlated two-law conflict-chain cases, independently varied convergence/branching/guards/derived-functional clashes, 4/6/8 conflicted depths and source corroboration. Actual complete certified cap comparisons:

| Total logical units | Static+replay | Indexed+replay | Static+partition | Indexed+partition |
|---:|---:|---:|---:|---:|
| 32,768 | 8 | 8 | 8 | 9 |
| 131,072 | 11 | 12 | 13 | 16 |
| 524,288 | 18 | 19 | 19 | 22 |
| 1,000,000 | 22 | 24 | 24 | 24 |

Every completed result matches the independent exhaustive oracle, no false invariance. Indexed+partition beats static+replay on all 22 paired completed cases, median .549×. Two depth8 convergent cases (256 repairs each) cannot complete strong static+replay, indexed+partition completes around 539K total vs indexed+replay 824–825K. This remains exponential in general; no unlimited paraconsistent inference or automatic global repair.

## Reproduction

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_repair_reasoning.py
python -m goa_yellow.benchmark_repair_reasoning --hkb-core /authorized/core.py --out REPAIR_REASONING_RESULTS.json
python -m goa_yellow.benchmark_repair_transfer --hkb-core /authorized/core.py --out REPAIR_TRANSFER_RESULTS.json
```

Keep ordinary direct and fail-closed HKB behavior unchanged. Explicit local repair-hypothesis request/route only; indexed+partition is promising for many correlated alternatives, simple strong static remains a valid cheap control. No native readout or physical execution admission, no HKB writes, no second memory.
