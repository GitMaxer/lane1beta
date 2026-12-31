# P157 — Exact durable 64D point dictionary: qualified prototype

Independent fresh actual source fixtures. Exact canonical wire bytes reconstructed, pinned cold snapshot restores exact decisions. Binary64 point dedup only; no approximate vector merge or factual cache. Strong baseline zlib9 over canonical JSON.

| Seed | Panel | Unique points | JSON zlib bytes | Dict zlib bytes | Reduction | Dict encode+zip ms | Dict unzip+decode ms |
|---|---|---:|---:|---:|---:|---:|---:|
|10663|alias|42|40846|27139|33.6%|8.41|6.66|
|10663|high-load|55|70445|47380|32.7%|11.84|7.81|
|10663|append|56|72588|48062|33.8%|13.10|7.90|
|10667|alias|42|40945|27165|33.7%|8.00|6.26|
|10667|high-load|55|70393|47393|32.7%|13.05|7.96|
|10667|append|56|72508|48078|33.7%|13.75|8.68|

All six storage tests pass ~32.7–33.9% smaller than strong compressed JSON. Encoding+compression also faster on this host fixture; decoding ~6–9 ms vs direct JSON unzip ~0.5–0.8 ms, so tradeoff favors durable storage rather than hot read. Ten malformed extent/id controls refused, bounded expansion before materializing duplicate points. No raw source arrays stored or published, no physical ticks/default.
