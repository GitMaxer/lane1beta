# HDC42 — compact tensor memory does not beat exact native DHT for approximate address search

24 actual native SBC DHT objects with explicitly synthetic IID/clustered episode addresses, 384 query addresses, 4 HDC configurations=1536 approximate decisions. Exact rerank over the entire candidate inventory matched native exact full window on 48 audits (2 sizes of code dimension ×24); all 24 actual post-store stale windows refused. No physiology or native result mutation. Native exact DHT produced original-source top5 for all 384 queries. Best HDC shape d64 (D16384 across four shards), candidate64:

| N/mode | Exact top5 entries recovered | Original episode in HDC exact-reranked top5 | Original in stock LSH | Exact origin |
|---|---:|---:|---:|---:|
|256 IID|168/320|57/64|48/64|64/64|
|256 cluster|221/320|57/64|51/64|64/64|
|1024 IID|65/320|35/64|45/64|64/64|
|1024 cluster|93/320|31/64|47/64|64/64|
|2048 IID|38/318|23/64|50/64|64/64|
|2048 cluster|43/320|23/64|46/64|64/64|

At N2048 the HDC shadow is also ~3.7–4.4× slower than actual validated exact bitmap for these query windows (new tensor source-window plus exact subset ranking); reference retains dense expanded component cache and key tables, report separately. At N256 initial advantage over stock LSH does not survive load and exact bitmap remains stronger. This is negative evidence against using sign-bundled tensor candidates to replace existing native DHT. The synthetic versioned pointer memory HDC39 remains a separate use case, only for qualified addresses; no semantic authority. Preserve the exact DHT HDC16 and wait for actual physiological HDC27.
