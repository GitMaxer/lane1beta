# Y69: conservative greedy shortlist with whole exact fallback
Research-only integration of Y68 omitted-rival bound, evaluated on
both completed seed3803 Y54 native captures (same actual common-time W).
At every candidate and stage, prove known rival above the upward
bounded omitted maximum. When any row is unresolved, invoke the
entire existing Y67 full-vocabulary selection, not a mixed heuristic.
For near-equal FP64 utility, likewise invoke exact full selection.
Three unit tests cover clear, hidden dominant rival and tie cases.
Actual: all 2,808 candidate/probe rows per arm certified, zero fallback
calls, same 12 ordered choices as original actual full proposal and
independent rectangular exact selection. Max margin delta 8.88e-15,
objective delta 6.75e-14 (not bit-identical). Largest streamed FP64
chunk 8,454,144B, excluding other allocations. Timing including bound
construction 0.264/0.258s vs 0.260/0.299s exact, no reliable wall-clock
speedup; repeated measurements needed. No execution authority, no
native hook, no improvement in Y54 replay retention. The next
mechanism should target acquisition/retention, not optimize this
selection further without a real new bottleneck.
