# GOA-YELLOW: bounded positive recursive reasoning

## Scope and semantics

A separate research operator, not a replacement for the acyclic nested reasoner. It uses actual pinned HKB Ultimate Map and Law declarations, a caller-authorized complete catalog pin, and existing catalog issuance to independently validate declaration shape/type/digest. HKB's own `Law` disallows direct self-head paths; mutually recursive role declarations are the supported representation. All reachable derived heads must be nonfunctional set-valued relations. Functional observed premises and guards may be used if their current slot is unambiguous. Any reached observed conflict, stale relevant law, or functional derived head refuses. Guards remain strictly observed-only; missing is open-world, never negative. Unrelated admitted declarations are not activated.

For fixed observations O and authorized positive typed laws, let T(R)=O∪{(a,h,b): a guarded declared ordered path from a to b exists in R}. The relevant finite least fixed point is obtained by query-demand continuation subscriptions. Each continuation is identified by grounded head slot, rule, path position and endpoint; a single witnessed prefix suffices under positive set semantics. Newly inserted endpoint values are propagated only to prior subscribers; new subscribers consume the current values. Closed slot reads are local, immutable and bounded; no HKB global fact enumeration or write. The operator retains one actual ranked witness per distinct ground fact, not every possible derivation. Rank 0 is an observed leaf with the entire matching current source receipt set. Conditional rank = 1+max(child ranks), with strictly prior child indices and an observed guard receipt if required. No seed means no derived fact, even in a cyclic role graph.

Output distinguishes `fact` (all returned values observed), `conditional_derived`, `unknown` under observed-guard semantics, `refused`, and `hypothesis` on insufficient budget. A hypothesis/refusal exposes no qualified result or proof nodes. Rank/dependency/demand/row/state/work caps are all explicit; the logical work model is not a measurement of CPU, biological energy or wall time. Neither GOA nor the certificate provides HKB independent law support or native execution permission.

## Exact independent acceptance

The default standalone `verify_recursive` retains opposite-method replay for diagnostic comparison. `completeness_mode='closure'` instead verifies every ranked proof node against current HKB source rows, ordered laws and observed guards, then independently checks the *final* query-demand table:

1. Every reported node is grounded: rank 0 exactly matches observed source/version receipts; every derived node follows a declared law using strictly smaller ranks.
2. For every query-reachable grounded slot, all current observed values occur as observed nodes; no required demand is missing, no extraneous demand or observation slot is admitted.
3. For each authorized competitor rule at each demanded subject, evaluate every reachable ordered final-table path; all endpoints must occur in the corresponding head slot. Missing guards are accounted separately and never activated.
4. Exact output values and observed/derived status must match the complete root table.

The first condition proves soundness by rank induction. The remaining conditions prove query-relative closure under every positive declaration; the least model lies within any closed model containing O. Together they establish equality at the root (least-fixed-point sandwich), without recomputing iterative derivation. An omitted output or missing intermediate demand fails. Witness-only mode does **not** certify completeness. The `certified_recursive_read` wrapper pools read+independent verification work and emits a result only when both finish under the same total cap. All computation remains query-local, disposable and read-only.

## Reproduction and results

Pinned actual HKB external source Git blob `c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31` (never vendored). Run from package parent:

```sh
GOA_HKB_ULTIMATE_CORE=/authorized/core.py python -m pytest -q goa_yellow/test_recursive_reasoning.py
python -m goa_yellow.benchmark_recursive_reasoning --hkb-core /authorized/core.py --out RECURSIVE_REASONING_RESULTS.json
```

9 actual-HKB test groups passed including integer cap sweeps, exact catalog mismatch/stale scope, no-seed cycle, guarded conflict, multi-type three-role cycle, forged rank/source/child/law, omitted value and required demand, and no partial certified output. Fresh oracle panel: 318 synthetic actual HKB worlds, including 150 mixed random 2–4-role ring topologies with distinct alternatives, guards and ordered path lengths 1–4. Three methods (delta continuation, strong dirty dependency-triggered whole-rule re-scan, full repeated scan) made 954 exact matches to independent global synchronous finite closure; 945 ranked witness + opposite replay checks and 945 independent closure-certificate checks pass. Three refusal worlds × 3 methods are not counted as positive/unknown certifications. Source rows generated synthetically on the actual HKB API, not actual organism reasoning.

Scaling panel: 30 chain/cycle/branch fixtures at 8,16,32,64,96 vertices and left/right-oriented recursive bodies. Same cold actual-HKB catalog issuance, work and structural budgets; caller pin creation identical outside per-read cap. Complete reads delta 30/30, dirty 26/30, full scan 24/30. Old repeated verifier admits only 26/30 delta reads; independently checking the final closed table admits all 30/30. At each actual pooled read+certificate cap:

| Total logical units | Delta | Dirty scan | Full scan |
|---:|---:|---:|---:|
| 1,024 | 3 | 2 | 2 |
| 4,096 | 12 | 8 | 7 |
| 16,384 | 21 | 15 | 14 |
| 65,536 | 24 | 23 | 21 |
| 262,144 | 29 | 26 | 23 |
| 1,000,000 | 30 | 26 | 24 |

Left-oriented 96 chain, 95 reachable values: delta read 4,235 vs dirty 35,959. Opposite replay makes both total work 41,627 (no net acceleration); final closure certificate total 9,418 vs 41,142 (4.37× lower). Right-oriented 96 chain: delta output 95 values, read 83,480 + certificate 88,229 = 171,709; dirty scan and repeated scan fail state caps, opposite replay cannot certify. Query demand can still be quadratic in dense/right-recursive structures; this is not unlimited reasoning. Very small tasks should retain direct or acyclic cheaper paths. No persistent cross-generation computation, dynamic deletions/differential semantics, nonmonotone/functional recursion, all-witness source support, geometry or native readout were qualified.

## Research context

Primary references: [Differential Dataflow, McSherry et al., CIDR 2013](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf); [Bancilhon et al., Magic Sets and Other Strange Ways to Implement Logic Programs, 1986](https://doi.org/10.1145/6012.15399). This implementation uses only positive set-valued finite fixed-point demand/delta reasoning within one immutable snapshot; it is not an implementation of differential dataflow or general Datalog.
