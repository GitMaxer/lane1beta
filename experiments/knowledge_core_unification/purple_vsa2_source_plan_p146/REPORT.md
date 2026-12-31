# P146 — Immutable source qualification plan: qualified prototype

Fresh actual BPE observations; 1,008 query cases across two seeds, exact complete Candidate equality including refusal and authority fields. The compilation only accelerates source lane lookup and checks source provenance once on immutable pinned lanes; every query still revalidates its observed receipt, applies alias veto and performs numerical M. No factual or winning-result cache.

| Seed | Panel | Queries | Baseline (s) | Plan (s) | Speedup | Compile (ms) |
|---|---|---:|---:|---:|---:|---:|
|10571|aliases|200|1.030|0.070|14.73×|6.78|
|10571|high_load|304|3.429|1.943|1.77×|3.44|
|10573|aliases|200|1.011|0.078|12.88×|4.10|
|10573|high_load|304|3.627|1.534|2.36×|3.80|

Both seeds passed preregistered >=1.5× two-panel gate. Stale revision plan refused, revoked alias no longer qualified, canonical retained. Shallow containers 880/2416 B, not full heap size. Host CPU was concurrently running native arms, so timing is workload-specific median, not a sustained production claim. No neural ticks, no semantic generation claim, no default change.
