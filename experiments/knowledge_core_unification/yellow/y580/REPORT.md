# Y580 — Actual native replay of exact lazy joint intervention

Locked replay on all three Y574 owners and the same exact intervention
objective. Unlike Y578's offline prediction, these are newly executed
native candidate/commit computations. 298 committed + 248 explicitly
speculative = 546 actual computations, with independently replayed
raw branch, signed connector, comparator, tonic and event receipts.
No rejected candidate was credited from its optimistic bound.

| Owner | Committed route ticks (unchanged) | Old speculative | Actual lazy speculative |
|---|---:|---:|---:|
| 28451 | 36 | 95 | 82 |
| 28453 | 57 | 119 | 114 |
| 28457 | 25 | 52 | 52 |
| Total | 118 | 266 | 248 |

- 118/118 selected physical rows exactly equal old exhaustive evaluation:
  source, time, branch/delivered input, current comparator, native spikes,
  own Mesh, readback, chemistry, actual tonic, signed edge, and route chain.
  90/118 complete raw rows also match with process-local authentication
  metadata. Remaining 28 differ in owner/root-derived authentication
  scope/seal metadata only; independent physical parity verified.
- 6/6 correct factual fields still qualified, all 3 reverse shams refused,
  unchanged exact source/h and budgets, no added committed route ticks.
- Speculative native computations −18/266 (6.77%); the predicted Y578
  count matches exactly. Observed wall time was slower under nonmatched
  concurrent load. No wall-speed, knowledge-learning, energy, or speech
  improvement claim. No new owner-generalization test: this is controlled
  replay of the same three owners. Default remains off.
- Raw private local evidence not published; compact metrics and code only.
