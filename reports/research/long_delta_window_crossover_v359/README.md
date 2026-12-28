# V359 actual native DHT complete read-window crossover

At capacity 512 actual native residents, reproduced the pinned sensory source (1753 initial physical owner clocks, 1781 physical independent receiver clocks, 414 mutation clocks and 120 actual native stores/capacity evictions across scenarios). Fixed total query count, 96 reused identities vs genuinely fresh query identities and one vs many read windows separated by actual writes. Index setup, freshness proof and refresh included; native stock approximate retrieval separately labeled, not an exact semantics equivalence. Every full score/ranking/hit agrees across exact methods; independent scalar every eighth. 

|Repeated|Write-separated windows|Distinct codes|Exact comparisons|delta ms|hybrid ms|packed ms|native ms|
|---|---|---|---|---|---|---|---|
|False|1|1536|1536|311.84|355.79|1558.54|528.56|
|False|16|1536|1536|556.99|1134.71|2074.76|553.01|
|True|1|96|1536|351.66|261.58|1268.62|462.56|
|True|16|96|1536|502.78|912.13|1809.65|482.07|

Timings are paired local CPU observations, not hardware-independent speed claims. No concurrent/ABA guarantee. Source: [Dynamic compressed self-index, ESA 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.6/LIPIcs.ESA.2026.6.html).

Raw machine-readable receipts: [summary.json](summary.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
