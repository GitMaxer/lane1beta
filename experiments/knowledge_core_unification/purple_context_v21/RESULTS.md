# P21 — exact reusable basis for training-only projector credit
Actual replay of P19 seed2963 context-hard with common writer and
canonical anchor bank, 1,168 native physical ticks, 135 SLL updates,
40 native free calls, 7 tests PASS. Every 135 actual teacher
projector direction and compensation statistic exactly matched the
uncached reference; all three real training-wave feature/score/W
and source/trace receipts match the original independent run
exactly. All four native panel receipts (stock initial, actual
initial, A3, negatives) exact; held A3 7/16 both.
 
83 cache hits, 4 misses (remaining 48 calls had no protected
anchors), 4 retained entries within cap8. On actual hit calls,
median geometry-only 609,576 ns uncached vs 249,230 ns cached
(~2.45×), measured with alternating evaluation order. Cold median
591,354 vs 815,672 ns. Summed hit geometry 52.20 ms vs 26.01 ms;
the gain is small relative to actual full organism wall time.
Actual verifier ran both methods, not a whole-runtime benchmark.
 
Cache only basis, never current source permit, fact context, W,
logits, target prediction or actual activation. Check tensor owner
identity/version AND exact cloned content; tests reject nonversioned
mutation, reorder, stale subset or eviction. No default/main
change. Candidate for local training geometry acceleration when
many anchors/positions; no claim of global GPU/CPU speedup.
