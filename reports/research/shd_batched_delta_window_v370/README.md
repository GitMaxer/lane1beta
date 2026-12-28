# V370 actual native DHT complete read-window crossover

At capacity 512 actual native residents, reproduced the pinned sensory source (2410 initial physical owner clocks, 2430 physical independent receiver clocks, 534 mutation clocks and 120 actual native stores/capacity evictions across scenarios). Fixed total query count, 96 reused identities vs genuinely fresh query identities and one vs many read windows separated by actual writes. Index setup, freshness proof and refresh included; native stock approximate retrieval separately labeled, not an exact semantics equivalence. Every full score/ranking/hit agrees across exact methods; independent scalar every eighth. 

|Repeated|Write-separated windows|Distinct codes|Exact comparisons|delta ms|batched ms|dedup ms|hybrid ms|packed ms|native ms|
|---|---|---|---|---|---|---|---|---|---|
|False|1|1536|1536|330.02|277.21|382.92|257.07|1315.50|481.11|
|False|16|1536|1536|425.66|413.94|414.88|907.61|1732.41|460.60|
|True|1|96|1536|287.96|294.34|86.24|275.64|1323.34|474.52|
|True|16|96|1536|462.89|450.28|455.63|939.55|1968.65|454.82|

Batched method groups actual query keys within a bounded chunk (numeric scratch only, not RSS); dedup exact full query tuple inside each freshly verified immutable window, no across-write reuse. Timings are paired local CPU observations, not hardware-independent speed claims. No concurrent/ABA guarantee. Source: [Dynamic compressed self-index, ESA 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.6/LIPIcs.ESA.2026.6.html).

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
