# P148 — End-to-end batched source-qualified reading: qualified prototype

Two fresh native input seeds, 1,008 independent source receipts: full Candidate equality to both scalar read_alias and sequential P146 Plan. Identical stable512 M in all arms. Every receipt separately qualified, all numerical scores computed for distinct addresses in the current request only, no persistent fact/answer/winner cache. Scoped alias veto and conflict semantics retained.

| Seed | Panel | Source receipts | Unique numerical keys | Plan s | Batch s | Speedup |
|---|---|---:|---:|---:|---:|---:|
|10589|aliases|200|24|0.0676|0.0355|1.91×|
|10589|high_load|304|144|1.2391|0.0493|25.14×|
|10597|aliases|200|24|0.0692|0.0361|1.92×|
|10597|high_load|304|144|1.2707|0.0481|26.42×|

Both high-load gates pass, 25.1× and 26.4× against the already compiled source reader, 304 queries each. Alias panel ~1.9×; stale pin refusal and local alias revocation/canonical retention controls pass. Batch computation transient; timing excludes compile separately accounted for in results. No neural ticks, no default activation. A single-latency claim does not follow from these batch measurements.
