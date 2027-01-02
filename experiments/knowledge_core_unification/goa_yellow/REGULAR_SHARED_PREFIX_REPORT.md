# Single-shot right-regular typed prefix sharing (GOA-YELLOW, optional)

## Mechanism

Existing exact right-linear regular-product BFS independently evaluates each
rule's extensional prefix at each reachable (subject, nonterminal) state.
Repeated prefixes may share an exact finite set frontier; one actual ordered
witness per endpoint is sufficient for the existing compressed proof contract.
This optimizes evaluation, not epistemic authority. All declared relevant
competitors, typed roles, current fit pins, observed guard statuses, actual
current source receipts and ordered proof/rank validation remain required.
The caller still supplies a complete catalog. No missing guard is treated as
negative; a conflicting current reachable guard refuses. No cycle can
bootstrap acceptance absent an actual observed head/terminal grounding.

Three experimental modes were tested:
* per-state repeated-prefix complete-frontier memo, bounded 4096 entries;
* static per-head prefix trie with independently observed-guard enabled
  branches, separate set-only grouped closure verifier;
* bounded **single-call query-wide** prefix reuse keyed by actual current
  (subject, typed role tuple), across nonterminals with common source domain.
  Same current observed slot closure/witness chain can serve different
  productions after their independent current guard checks. No global
  knowledge scan or reuse across Map or request boundaries. Separate
  verifier independently computes set-only closure and independently shares
  current prefix endpoints; it does not trust any producer memo or use
  producer witnesses for completeness. The ordinary original full verifier
  independently checks resulting proof/closure again in benchmark.
* conservative optional multi-hop admission: only repeated prefixes of
  length >=2 retained; paths with no such repeated prefix take ordinary
  exact path enumeration. Admission is grammar shape only, never factual
  or learned confidence. All admission and cache bookkeeping costs counted.

All code remains in detached optional modules and does not change standard
regular, narrow, generic or learned routing defaults.

## Prospective pinned actual U16 tests and controls

1. **V1 naive local memo:** 27 fresh typed sparse fixtures, 18 exceed
   existing 32-law hard cap (both refuse; no cap relaxation), 9 eligible all
   exact. No win: median +5.63% shared/+2.16% mixed/+0.58% disjoint,
   no completion difference. Preserve original source snapshots and
   REGULAR_PREFIX_V1_RESULTS.json.
2. **Admitted local trie:** fresh 27 independently generated typed sparse
   fixtures with <=32 declared rules, 25 complete each strongest exact
   regular variant (2 all limited), no mismatches/partial proof. Shared
   6/9 wins median .927× original cold, aggregate293105 vs347013;
   mixed5/9 median.983×, aggregate521747 vs548629; disjoint all seven slower
   median1.094×. Pooled65K trie-producer19 vs cold18, combined18; other
   caps ties. Generic delta weaker, preserved. REGULAR_TRIE_RESULTS.json.
3. **Query-wide reuse (same current request):** fresh 27 cases, 25 complete
   each, 2 all limited, zero errors. Shared9/9 wins median.687× cold,
   aggregate331572 vs525181; mixed9/9 wins median.738×,
   461558 vs686823; disjoint all seven slower median1.061×. Actual pooled
   caps16K/65K query-wide3/19 vs original regular2/15, best tested local
   trie2/15; 262K25/25. Generic delta weaker. REGULAR_WIDE_RESULTS.json.
4. **Fresh structural multi-hop admission transfer:** another 27 actual
   independently generated typed sparse fixtures, 25 complete each, two all
   limited, zero errors. Shared7/9 wins median.784× cold, aggregate269380
   vs377232; mixed9/9 median.795×, 480791 vs670779. Disjoint all seven
   slower but median now merely1.00459× (aggregate644976 vs642056),
   compared to query-wide all-prefix685009 and local trie699607. Pooled
   caps16K/65K multi-hop4/20 vs original4/16, local trie3/16, wide
   all-prefix3/21. 262K and 524K all25. Thus conservative admission
   trades one 65K completion vs always-wide for avoiding the low-budget
   regression and near-disjoint overhead; preserve both optional modes.
   REGULAR_MULTIHOP_RESULTS.json.

For each completed test the independent raw full finite bottom-up closure
oracle compares exact output status and endpoint membership (observed vs
conditional). The current proof contract compresses one ordered witness per
endpoint, not every exponentially many alternative path. All enabled
alternatives are included in complete closure. Full-current ordinary
verifier independently rechecks wide/trie outputs; sampled ordered witness
expansion validates actual source rows, current generation/scope and law
sequence. Eight actual focused pytest groups passed, including 140 mixed
small model comparisons, empty cache boundary, missing/conflicting guard,
ungrounded unknown cycle, stale pin/functional ineligible grammar,
omitted product state/terminal alternative and strict total budget.

**Recommendation:** optional single-shot query-wide shared-prefix
computation for structurally repeated multi-hop right-linear typed
grammars, with conservative structural multi-hop admission and existing
ordinary fallback for disjoint/small/narrow. No global store, no revision
cache, no learned adaptive gain claim. Use best cold current regular or
narrow operator for other shapes; the naive local memo and disjoint
negative are significant. No HKB write, native event or empirical support.
