# Night Lab cumulative evidence ranking

Scores guide review only: `2E + 2I - C - 2R`. E evidence, I likely impact, C cost, R risk, all from 0 to 5. Confirmed defects and experimental diagnostics are separate types; actual G3 acceptance is not established by this ledger. Later rounds should append rows and rerank with new evidence, preserving negative/blocked results.

| ID | Finding | E | I | C | R | Score | Disposition | Evidence |
|---|---|---:|---:|---:|---:|---:|---|---|
| 01-A | Global RNG receipt admission before native branch writes; no silent NumPy coercion | 5 | 4 | 1 | 1 | 15 | Verified candidate | [Round 01](round-01.md) |
| 02-A | Full recovery preserves observed zone exposure union and native replay admission | 5 | 4 | 1 | 1 | 15 | Verified candidate | [Round 02](round-02.md#a-native-physical-recovery-loses-earlier-exposed-zones--verified-candidate) |
| 01-C | Distinct generator restore ownership across native sections; shared within-tree generator alias | 5 | 4 | 1 | 2 | 13 | Verified candidate within documented scope | [Round 01](round-01.md) |
| 02-C | Dendritic receipt type / batch reset threshold / exceptional clock admission before writes | 5 | 3 | 1 | 1 | 13 | Verified candidate, owner-local | [Round 02](round-02.md#c-dendritic-owner-partial-event-writes-and-exceptional-clock-overflow--cheap-admission-candidate-finite-guard-experimental) |
| 01-B | Optional authenticated content scan to catch unversioned raw writes and stale external cache | 5 | 5 | 4 | 2 | 12 | Experiment-only opt-in (real CPU evidence, G3 cost unknown) | [Round 01](round-01.md) |
| 02-B | Dtype-conditioned direct calcium survivor under cancellation; stable passive ratio | 5 | 2 | 1 | 1 | 11 | Verified candidate, rare numerical conditions | [Round 02](round-02.md#b-representable-calcium-survivor-erased-by-cancellation--verified-candidate) |
| 02-Cx | Strict finite dendritic event and candidate receipt check, staged owner commit | 5 | 4 | 4 | 2 | 10 | Experiment-only opt-in, GPU cost unknown | [Round 02](round-02.md#c-dendritic-owner-partial-event-writes-and-exceptional-clock-overflow--cheap-admission-candidate-finite-guard-experimental) |
| 02-E | Nonconsecutive Mesh clock receipts are not explicit silent events | 4 | 3 | 3 | 3 | 5 | Deferred, semantics needed | [Round 02](round-02.md#e-mesh-missing-observations-are-not-silent-ticks--deferred) |
| 02-D | Linear coupled integration diagnostic; symmetric subflows reduce voltage error | 5 | 3 | 4 | 4 | 4 | Offline experiment only, no native physics replacement | [Round 02](round-02.md#d-exact-step-is-local-not-the-exact-coupled-three-compartment-solution--independent-mathematical-diagnostic) |
| 01-D | Complete semantic selective-path snapshot preflight; deliberate generator aliases across export sections and Python cached Gaussian domain | 2 | 4 | 3 | 3 | 3 | Deferred, not fixed or validated | [Round 01](round-01.md) |
