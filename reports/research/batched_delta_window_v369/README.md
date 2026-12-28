# V369 actual native DHT complete read-window crossover

At capacity 512 actual native residents, reproduced the pinned sensory source (1753 initial physical owner clocks, 1781 physical independent receiver clocks, 414 mutation clocks and 120 actual native stores/capacity evictions across scenarios). Fixed total query count, 96 reused identities vs genuinely fresh query identities and one vs many read windows separated by actual writes. Index setup, freshness proof and refresh included; native stock approximate retrieval separately labeled, not an exact semantics equivalence. Every full score/ranking/hit agrees across exact methods; independent scalar every eighth. 

|Repeated|Write-separated windows|Distinct codes|Exact comparisons|delta ms|batched ms|dedup ms|hybrid ms|packed ms|native ms|
|---|---|---|---|---|---|---|---|---|---|
|False|1|1536|1536|294.54|418.16|262.41|302.74|1423.76|546.74|
|False|16|1536|1536|399.57|392.22|399.95|873.42|1674.31|442.65|
|True|1|96|1536|378.79|296.62|95.89|298.50|1598.28|431.07|
|True|16|96|1536|445.38|432.02|451.81|885.30|1829.50|498.85|

Batched method groups actual query keys within a bounded chunk (numeric scratch only, not RSS); dedup exact full query tuple inside each freshly verified immutable window, no across-write reuse. Timings are paired local CPU observations, not hardware-independent speed claims. No concurrent/ABA guarantee. Source: [Dynamic compressed self-index, ESA 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.6/LIPIcs.ESA.2026.6.html).

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
