# V373 actual native DHT complete read-window crossover

At capacity 512 actual native residents, reproduced the pinned sensory source (1753 initial physical owner clocks, 1781 physical independent receiver clocks, 414 mutation clocks and 120 actual native stores/capacity evictions across scenarios). Fixed total query count, 96 reused identities vs genuinely fresh query identities and one vs many read windows separated by actual writes. Index setup, freshness proof and refresh included; native stock approximate retrieval separately labeled, not an exact semantics equivalence. Every full score/ranking/hit agrees across exact methods; independent scalar every eighth. 

|Repeated|Write-separated windows|Distinct codes|Exact comparisons|delta ms|batched ms|dedup ms|hybrid ms|packed ms|native ms|
|---|---|---|---|---|---|---|---|---|---|
|False|1|1536|1536|350.17|425.77|285.16|330.16|1398.09|457.42|
|False|16|1536|1536|423.95|407.93|400.22|870.73|1622.76|407.93|
|True|1|96|1536|351.60|378.09|79.66|288.95|1194.17|477.56|
|True|16|96|1536|422.45|419.83|417.31|772.16|1644.73|420.33|

Batched method groups actual query keys within a bounded chunk (numeric scratch only, not RSS); dedup exact full query tuple inside each freshly verified immutable window, no across-write reuse. Timings are paired local CPU observations, not hardware-independent speed claims. No concurrent/ABA guarantee. Source: [Dynamic compressed self-index, ESA 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.6/LIPIcs.ESA.2026.6.html).
Exact native main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f, only untracked research modules copied; tracked tree unchanged.

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
