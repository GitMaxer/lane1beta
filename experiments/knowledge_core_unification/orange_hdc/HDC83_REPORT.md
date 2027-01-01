# HDC83 — exact detached COW stage and per-pass source receipt identity dedup

Four seeds, actual SBC class, synthetic source addresses, full JSON pin and reference decision every admitted write. Read-only proxies for untouched mutable state, touched graph/container copies, exact finalize and source revalidation. Same receipt **object identity** dedup only per synchronous pass. Aggregate evidence:
- 1024 exact full-state decisions; 160 source demotions; 80 rollback probes; 256 exact queries on actual detached native DHT.
- Actual source validity calls 115,530→16,406 (85.8% fewer), no cache across calls. Median whole transaction speedup 1.069×; range 1.011–1.110×. Full-state JSON pin still dominates.
- Separate actual staging capacity 512, 12 samples: median stage speed 13.46×, Python traced peak ratio 1.70×. This is not whole-transaction or whole-organism performance.
- Separate actual staging capacity 4096, 12 samples: median stage speed 18.46×, Python traced peak ratio 1.93×. This is not whole-transaction or whole-organism performance.

Exact CPU isolated scope only. No live concurrent guarantee, no owner migration or runtime default. Unexpected mutation of proxy refuses; no silent fallback. HDC84 binary pin and HDC85 combined end-to-end testing address remaining hot full scan cost.
