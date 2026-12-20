# V5 OOF span-phase margin attribution

**Historical diagnostic only.** This aggregates already-computed leave-one-family-out TRAIN target-vs-competitor absolute contributions; it does not refit a readout or imply a causal benefit from intervening on a tick.

| Position | OOF outcome | N | Four temporal phases share of absolute margin | Phase with largest pooled contribution | Largest phase share | Four scalar summaries share |
|---:|---|---:|---:|---|---:|---:|
| 0 | correct | 14 | 0.9999 | 3 | 0.7954 | 0.000051 |
| 0 | wrong | 20 | 0.9999 | 3 | 0.7366 | 0.000094 |
| 1 | correct | 10 | 0.9995 | 0 | 0.2725 | 0.000470 |
| 1 | wrong | 26 | 0.9996 | 2 | 0.2713 | 0.000371 |

## Interpretation

For first-subject decisions, inspect whether the same temporal phase dominates both correct and wrong margins across seeds; that would mean the readout relies on a late representation but that the phase alone is not target-reliable. For verb decisions, compare whether evidence is more distributed. Do not equate phase number with an exact physical tick interval without the producer’s bin-boundary contract.

The scalar activity summaries are retained as control features; small attribution is not proof they are useless under another state. Use fresh V6 traces and independent rescore before any P or H selection.

Source file SHA-256: `65bb4ccaa25f85c813f4dc6fc4f41ada3acc342b7b9433fe9e8b3d8841a107c8`.
