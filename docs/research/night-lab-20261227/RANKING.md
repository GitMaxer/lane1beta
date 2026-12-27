# Night Lab cumulative evidence ranking

Scores guide review only: `2E + 2I - C - 2R`. E evidence, I likely impact, C cost, R risk, all from 0 to 5. Confirmed defects and experimental diagnostics are separate types; actual G3 acceptance is not established by this ledger. Later rounds should append rows and rerank with new evidence, preserving negative/blocked results.

| ID | Finding | E | I | C | R | Score | Disposition | Evidence |
|---|---|---:|---:|---:|---:|---:|---|---|
| 01-A | Global RNG receipt admission before native branch writes; no silent NumPy coercion | 5 | 4 | 1 | 1 | 15 | Verified candidate | [Round 01](round-01.md) |
| 01-C | Distinct generator restore ownership across native sections; shared within-tree generator alias | 5 | 4 | 1 | 2 | 13 | Verified candidate within documented scope | [Round 01](round-01.md) |
| 01-B | Optional authenticated content scan to catch unversioned raw writes and stale external cache | 5 | 5 | 4 | 2 | 12 | Experiment-only opt-in (real CPU evidence, G3 cost unknown) | [Round 01](round-01.md) |
| 01-D | Complete semantic selective-path snapshot preflight; deliberate generator aliases across export sections and Python cached Gaussian domain | 2 | 4 | 3 | 3 | 3 | Deferred, not fixed or validated | [Round 01](round-01.md) |
