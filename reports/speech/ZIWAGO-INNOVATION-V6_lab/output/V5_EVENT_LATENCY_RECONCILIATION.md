# V5 archived event-latency reconciliation

**Status: PASS_ROWWISE_RECONCILIATION; historical evidence only.** This is teacher-forced first-position analysis for three supported V5 seeds; it is not a V6 forward, autonomous generation, or a causal P test.

## Reconciled counts

| Measure | Result |
|---|---:|
| Prompts | 36 |
| Fresh rows | 34 |
| Silent rows | 2 |
| OOF-correct among fresh | 14 |
| OOF-wrong among fresh | 20 |
| Fresh: zone onset = Mesh source onset | 34 |
| Fresh: comparator/emitted/raster total all match | 34 |
| Fresh rows with refractory/metabolic output blocks | 0 |
| Silent rows with comparator or spike | 0 |
| Sources at k < 8 | 1 |
| Correct among sources at k < 8 | 0 |

All 34 active rows have exact same-tick first zone spike, comparator crossing, emitted spike, and first Mesh source. The raw threshold-gate sidecar also reconciles each row’s comparator/emitted counts with the zone-raster count; none of those 34 rows is blocked by refractory or metabolic gates. Both silent rows have zero comparator/spike events.

## Timing vs archived first-word result

| OOF group | N | Median first source k | Source before k=8 |
|---|---:|---:|---:|
| Correct | 14 | 11.5 | 0 |
| Wrong | 20 | 10.0 | 1 |

Only one active row has source before k=8, and it is an OOF error. The correct group’s median onset is later (11.5 vs 10). These 34 rows cannot establish that earlier events hurt accuracy; they do show that an early-onset hypothesis alone is unsupported. Use V6’s native A/A plus exact pre-latch replay to test causality before any P branch.

## Provenance and limits

- `event_stage_audit.json` SHA-256: `4e9abbb18a04dc574d2f1579fb83bc27f0c3490e917338e7df24252e48a7d6b9`
- `threshold_gate_audit.json` SHA-256: `1c136c770d99ef35cb7dd574dc83f06eb469b4893c008ccba3aaddbef0a8fa35`
- `legacy_cv_failure_analysis_v4.json` SHA-256: `65bb4ccaa25f85c813f4dc6fc4f41ada3acc342b7b9433fe9e8b3d8841a107c8`
- The threshold audit explicitly marks post-latch membrane margin as an invalid proxy for cellwise comparator input; this analysis uses actual comparator/emitted counters and makes no pre-latch voltage inference.
- These are old V5 TRAIN teacher-forced traces. They guide the V6 question but do not replace M capture or P replay.
