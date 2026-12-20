# V5 event-latency strata (historical)

**Not V6 evidence; not causal.** Exact counts derived from the rowwise reconciliation; only three supported archived seeds and fresh first positions are scored.

## By target

| Target BPE ID | N | OOF correct | Accuracy | Median source tick | Range | k<8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1119 | 17 | 7 | 0.412 | 11 | 8–16 | 0 |
| 921 | 17 | 7 | 0.412 | 10 | 7–16 | 1 |

## By training family

| Family | N | OOF correct | Accuracy | Median source tick | Range | k<8 |
|---|---:|---:|---:|---:|---:|---:|
| train:0 | 10 | 5 | 0.500 | 11.0 | 8–16 | 0 |
| train:1 | 12 | 6 | 0.500 | 11.0 | 7–16 | 1 |
| train:2 | 12 | 3 | 0.250 | 10.0 | 8–13 | 0 |

This stratification is useful to spot a target/family imbalance before interpreting V6 threshold timing. It is not a test of the causal P effect; V6 must measure its own registered seeds and compare N, candidate and rotated controls.
