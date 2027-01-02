# GOA-YELLOW GY03 — selective routing across distinct actual operators

## Interface and protocol

This qualification uses real pinned U15 HKB Map/lookup/read, root's pooled
direct stage, actual path-trie extraction, evidence-gated guard-first,
minimal-role pooled BFS and targeted recurrence. Exact source SHA-256s in
`distinct_routing_metrics.json` pin the tested extractor, path extractor,
guard implementation, proof wrapper, router and harness. No new graph
operator was fabricated; no persistent HKB index, fact store, geometry,
neural weights or native physical execution.

Every query begins with the **same charged FAST direct probe** (cap 90). For
a declared law audit, direct observation is provisional, not completion of
conditional reasoning. Direct-only requests never graph-escalate. The four
real alternatives after FAST are:

- exact guarded path trie with independent current-view verification and one
  final proof (shared-prefix option);
- actual guard-first implementation (including its verified preflight retry);
- minimal declared-role pooled BFS plus the same proof wrapper;
- targeted recurrence from the already charged common direct view, verified
  again against the current owner/scope before exact slot extension.

Strong static controls include all four single operators, path-first and
guard-first cascades, minimal/recurrent-first, and a declared-shape rule.
All share prospective full query caps 128/256/512/1024/2048, and each
static arm dispatch costs one logical selection unit. The typed-shape
baseline pays declared metadata-processing work too. Model selection
precharges a bounded fee: declared law/path/guard/pin token operations,
four receipt/feature operations and at most three table lookups. No scanning
FIT examples during execution, no uncharged guard/answer lookups. These are
logical work units, not physical ticks, FLOPs, wall time or ATP.

`pairwise_routing.py` stores compact numeric regret aggregates by hierarchical
context bins. Features are declared law/guard counts, depth, shared prefixes,
role/pin counts, already measured direct rows/work, verified flag and remaining
cap. No family label, entity, source label, answer, unseen slot, or HKB object
is required by the table. FIT uses actual alternative outcomes **under the
charged routing fee**, compared to the full-budget static anchor. Mean switch
requires nonnegative group-balanced expected quality delta and ≥.005 utility
gain. Safe switch additionally requires zero observed regressions and
nonnegative per-group quality, ≥.005 worst-group utility gain, then independent
CAL support and zero actual proposed-switch losses. A model-load activation
check `has_switches` permits immediate static fallback without a query fee
when the table is empty. Empirical safety is not a population-wide theorem.

Fresh disjoint FIT 108, residual CAL 108, admission 108, novel held 120 owners.
Held topology families include repeated role cycles, corroborating source
receipts, inactive/conflicting/dual guards, heterogeneous fanout, convergent
paths, multiple shared laws, stale scope pins and law collision. FIT config
selection (before CAL/GATE/HELD) chooses path fraction 1/3, minimal 1/4,
guard extraction .8 / guard allowance .25, recurrent 8 rounds.
FIT static anchor = exact path. 768 actual paired-feedback rows each FIT/CAL,
1,011/1,009 actual stage calls, 179,630/179,296 charged work (including
prefix probes and decision fees as recorded). 96 group-supported pair
estimates across context bins, **zero positive mean/safe candidates**;
empty table, no CAL-approved switch. This is a genuine negative result, not
a failed group-support check.

## Independent gate

| Policy | Correct/108 | Work | Utility |
|---|---:|---:|---:|
| **path single** | **91** | **14,000** | **.806439** |
| path-first cascade | 91 | 14,252 | .804616 |
| guard-first cascade | 83 | 16,396 | .725725 |
| guard single | 78 | 25,556 | .670605 |
| minimal single | 76 | 26,303 | .653147 |
| recurrence single | 69 | 22,741 | .586792 |
| mean/safe switch attempted | 91 | 15,012 | .804352 |

All learned candidates **refused** by strict +.005 utility gain gate and
path single selected before held. The empty-table attempted policies were
intentionally charged their proposed runtime fee (1,277 gate units, some
displacing other work), and made no switches. Their full result includes this
overhead; operational policy is the separately evaluated zero-model-fee path
static, not the attempted routing policy.

## Novel held

| Policy | Correct/120 | Work | Utility |
|---|---:|---:|---:|
| **gate-selected path single** | **96** | **17,898** | **.755356** |
| path-first cascade | 96 | 18,144 | .753930 |
| guard-first cascade | 80 | 18,752 | .619135 |
| guard single | 67 | 30,320 | .501342 |
| minimal single | 76 | 40,006 | .573587 |
| recurrence single | 75 | 23,199 | .572659 |
| mean/safe switch attempted (diagnostic) | 84 | 19,002 | .653017 |

Zero unsafe terminal claims and zero cap violations in all arms. Direct flood
12/12 correct without expensive mode. The learned attempt again makes zero
switches but pays 1,725 routing units; actual work increases 1,104 and 12
answers are lost (2 at cap 128, 10 at cap 256). At caps 512/1024/2048 all
correctness matches path. This is clear evidence that even a small explicit
selection fee can break near-boundary proof admission, so bypass inactive
models before any query-time feature processing.

Hindsight oracle across tested actual static policies under identical caps:
92/108 gate, **96/120 held**, same as path. The path control is already at
tested held semantic ceiling; this is not a theorem about all possible
operators or budgets. No post-held reconfiguration.

The path control's remaining held unresolved cases: dual guard mixed 8/12,
heterogeneous fanout 4/12, multiple shared laws 6/12, reconvergent 6/12.
All direct flood, repeated role, guard conflict, law collision, stale scope,
corroborating source-replica tasks are 12/12. At cap 128 only 6/24 succeed,
cap 256 19/24, 512 23/24, 1024/2048 24/24 each. This localizes work limits,
not a semantic proof bug; no unsafe outcomes.

## Recommendation

Keep the path-trie single operator as the strongest qualified static
experimental fallback. Do not activate the learned selector; empty switch
table should be disabled offline and incur zero query-time overhead. Guard
and recurrence remain useful independent mechanisms for prospective
difficult cases, but no causal routing gain here. Further work should target
actual path-plan budget thresholds, proof feasibility and reuse of verified
multi-law prefixes rather than weakening the CAL guard or adding model
capacity. A new task family in which alternatives genuinely beat path after
their metered overhead is necessary before reattempting adaptive selection.

Reproduce against the exact recorded source pins:
`GOA_HKB_CORE_PATH=/path/to/pinned/U15/core.py python -m experiments.knowledge_core_unification.goa_yellow.benchmark_distinct_routing`.
Tests: `test_distinct_routing.py`, **7/7 passed** with external pinned HKB
source; actual HKB tests skip when unavailable. Includes 216 real
operator/cap oracle checks, no unseen-world/answer access in context features,
paired gate invariants and group support/regression/empty activation tests.
