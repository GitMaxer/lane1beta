# GOA-YELLOW: ephemeral revision-local compatibility masks
Only a single trusted bounded revision-chain call accepts actual immutable HKB Map snapshots and complete current GraphViews. There is no public previous graph/token argument, no cross-call cache and no HKB writes. The actual current verifier runs for every step under combined cap; role/source/type/owner/generation/scope pins and complete slots including contradictions are checked. Strict query anchor retains exact ordered roles/seeds, depth, scope and dispatch; the view edge order must equal flat ordered slot receipts. Current mask indices are canonical IDs. On stale/incomplete/omitted/tampered/intent-changed input no graph. Failure resets prior for next valid step. Actual HKB does not expose a chronological revision ancestry proof; these are the immutable snapshots supplied in declared order, not claims of globally latest authority. Previously output graph is not accepted as external cache input.

Math: same ID with exact equal typed/source relation fields (subject,predicate,object,context,source,positive observation,functional/domain/target schema) licenses only reuse of its pair classification with another unchanged ID; generation and scope hashes are independently verified on both views and deliberately differ on revisions. Sorted unchanged IDs yield contiguous old-to-new index shift runs. For each unchanged vertex and each run, transfer only retained bits: ((old_mask >> old_start) & ((1<<len)-1)) << new_start. Apply to both compatible and forbidden masks. Removed IDs vanish. Classify each changed-vs-current pair once, with functional hard-clash precedence. Unknown pairs remain unknown. n(n-1)/2=unchanged pairs+checked frontier invariant. Whole new graph passes original/transpose validating constructor; never emits fake per-pair receipts. Previous query-local typed tags+mask graph are active only inside this one sequence; outputs are not a second store. Current verification, mask construction and independent structural validation all charged. The receipt is not a physiological cost or semantic proof.

## Full cap, fresh 60 sequences x12=720 actual Map steps
Protocol 4913bc879a3b36b688f7f831407f9b3d12e42f46825c4369d57614b3530d2894. Exact parity against full actual HKB pair classifier and all strong builders on every step. 1,536,984 old pair classifications reused, 432,216 classified; 275,496 classified on revision steps after first. All include full current verification (271008 shared logical units across panel). Final accounting charges both flattened edge and slot identifier materialization.

| Method | total metered work |
|---|---:|
| Incremental | 18,686,591 |
| same-code full direct mask | 24,904,198 |
| prior fixed pair + selected constructor | 39,416,222 |
| prior full grouped + mandatory audit | 27,768,104 |
| prior verified view selector | 22,937,644 |
| offline min of all four full controls |19,109,629 |

Incremental reduces total 18.53% vs strongest fixed previous selector, 24.97% vs same-code direct masks, and 2.21% vs offline min of full controls. Only 239/720 rows beat all full controls. Dense/forbidden revisions strong; sparse loses 144/144 vs direct fixed pair, typed chains mostly negative, n8 all negative, all-dirty and schema changes costly. Unrelated-scope and retraction revisions classify zero changed pairs if all retained tags unchanged (still independently revalidate entire current view). No unconditional promotion.

## Tight budgets, fresh 40 sequences x12x2=960 matched cells (4,800 attempts)
Protocol a0f5f3706e7b20223522aec060fd414c9775b7b3c942856258c7749469b254fa. First step cap 16n^2+128n, later cap 2n^2+32n or 8n^2+32n identical per method; all methods actually run under cap and every produced graph checked against full oracle. No past success can seed after a failed current step.

| Method | successful/960 | full-work incl failures |
|---|---:|---:|
| Incremental |384|16,163,764|
| same-code full masks |344|16,316,181|
| direct pair |432|18,270,192|
| grouped+audit |190|20,610,646|
| prior view selector |278|17,863,752|

**Aggregate tight-budget gate fails:** strongest direct pair 432 vs384; weighted full-cap gain not universal. At larger cap incremental284/480 vs direct282, but lower cap100 vs150. Niche: dense+forbidden-heavy across both caps increased from direct32/384 to80/384 (same-code full masks32, selector32), especially high cap; sparse 120 vs170, chains104 vs138, mixed80 vs92. Keep default-off, consider only known dense/forbidden revision-local workloads with low change rate; stable full current-view fallback is still required. Do not select merely by historical density or assume prior HKB generation authoritative. A future mathematical route can count retained occupied pairs before choosing transfer vs full direct masks; no such runtime selector claimed here.

## Validation and API
511 actual authored subset single revisions; explicit add prefix/mid/end, retract, same key source/object/role changes, conflict, unrelated scope, schema functionality and domain/target, all dirty. Exact-work replay and one-less refusal; zero budget; stale prior view, wrong owner, incomplete/missing/reversed edges, forged source, suppressed contradiction, changed role/seed order refuse and reset. No public prior token, >16 steps refuse. Source is actual HKB independence group. Tests distinguish classification from evidence (unknown is not negation). API build_revision_chain(tuple[RevisionInput(world,view,verification_budget,total_budget)],owner,reuse=True) -> tuple[RevisionResult]; inspect .ok, .work, .generation/.scope_version and graph. reuse=False is full direct-mask control. Inputs and outputs are bounded query-local detached reference only, no global geometry, no native readout or unverified factual promotion.
