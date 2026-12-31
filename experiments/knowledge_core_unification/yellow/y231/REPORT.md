# Y231 — variable evidence budget, useful conditional result and limits

**Detached candidate.** 4 fresh seeds 10427/10429/10433/10453 × 256/512D × cluster fraction 0/.55/.85 × noise .01/.025/.05, 288 matched model arms and 41,472 held 1/2/8-hop queries. 2/2 focused checks. No target access for input design; each checkpoint uses a fresh source-disjoint calibration cohort. Original learned Θ and Memory source authority unchanged. Each row aggregates eight worlds = 1,152 paths, budget is mean total active fit observations across two roles.

| Pool/noise | random40 correct/wrong/refused (budget80) | D40 (budget80) | D64 (budget128) | adaptive correct/wrong/refused; mean budget |
|---|---|---|---|---|
|0/.01|978/0/174|937/0/215|931/0/221|982/0/170; 62|
|0/.025|931/1/220|890/2/260|886/0/266|917/22/213; 50|
|0/.05|804/166/182|829/100/223|798/20/334|808/154/190; 75|
|.55/.01|1006/0/146|962/0/190|968/0/184|993/0/159; 110|
|.55/.025|944/30/178|935/1/216|947/0/205|974/3/175; 116|
|.55/.05|729/201/222|837/57/258|882/26/244|860/76/216; 125|
|.85/.01|888/101/163|980/0/172|983/0/169|970/2/180; 32|
|.85/.025|590/382/180|959/11/182|970/3/179|917/48/187; 32|
|.85/.05|187/788/177|854/110/188|878/84/190|811/138/203; 80|

**Conclusion:** for low-noise strongly clustered observations, adaptively selecting D-opt and stopping at 16/role saves 60% of the fixed40 observation budget while preserving most accuracy. At moderate clustering initial pool-only classification wastes observations; at higher noise the one-step proxy is too optimistic for composition (e.g. .85/.025 48 wrong vs D40 11). Do **not** make this stopping policy default. The fixed D/A acquisition gain from Y230 remains preferable where input diversity is poor; quality-sensitive acquisition should update its choice from actual accumulated conditioning instead of freezing pool-based mode, and model multi-step uncertainty separately. The proxy describes a variance heuristic, not a calibrated guarantee. No runtime, language or physiology claim. [Raw panel](results.json), [protocol](PLAN.md).
