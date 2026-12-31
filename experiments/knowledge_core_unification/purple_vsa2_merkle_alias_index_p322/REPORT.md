# P322 — Persistent deterministic Merkle source alias index: lifecycle performance
Unit deterministic root across insertion order, 500 scoped revisions exact versus P318. Benchmark each 200 updates and 20,001 queries, exact parity all60,003; CPU under concurrent native research. Compared stronger persistent dictionary with per-key pin and full ordered root digest, same generation discipline, and P318 sharded COW.
| keys | dict integrity total s | P318 shard total s | P322 treap total s |
|---:|---:|---:|---:|
|4096|0.200|0.311|0.248|
|16384|1.568|0.666|0.472|
|65536|12.082|3.997|1.786|
At4k conventional integrity dict faster; at65k treap ~6.8× total vs full-root integrity dict and ~2.24× vs sharded, path-only updates; CPU component timings in RESULTS. Plain dict without full integrity remains a different and usually quicker reference. No active runtime, no physical ticks.
