# HDC39 — independent tensor banks reduce nearest-correlation tails under equal trace

Fresh 4 seeds, 32 capacity panels × 32 × 7=7168 verified decisions; zero wrong released. Full-vocabulary 64 nearest probes × 50,257 × 7=22,515,136 exact candidate comparisons (self excluded from extrema). All 28 complete book audits zero duplicate/antipodal rows. Total trace constant 8192 B. Capacity counts /256 (depth2+4 combined):

| Load/Vocab | Full MAP | R2×1 | R2×2 | R2×4 | R3×1 | R3×2 | R3×4 |
|---|---:|---:|---:|---:|---:|---:|---:|
|256/16|250|250|249|250|247|250|247|
|256/128|239|224|235|238|227|226|233|
|1024/16|146|148|133|157|139|153|160|
|1024/128|80|64|69|85|82|81|88|

Full V=50257 book geometry:

| Mode | Packed book B | Median nearest abs cosine | Worst | Above .1/.2/.3 |
|---|---:|---:|---:|---:|
|MAP|25,731,584|.0679|.0791|0/0/0|
|R2×1|804,112|.1562|.2188|1342/2/0|
|R2×2|1,206,168|.1211|.1680|310/0/0|
|R2×4|1,608,224|.1025|.1230|52/0/0|
|R3×1|301,542|.2441|.3750|6339/172/4|
|R3×2|502,570|.1982|.3223|3207/50/1|
|R3×4|804,112|.1533|.2031|1112/1/0|

R2×4 nearest tail above .1 falls 1342→52 vs R2×1; packed book still 16× smaller than one-bit MAP. At M256 V128 recovery 238/256 vs 239/256 MAP. At M1024 V128 85/256 vs 80/256, insufficient reliability despite improvement. R3×4 slightly better high-load aggregate, but worse collision tail; R2×4 is the conservative candidate. All-bank update staged before commit; later-bank overflow and stale proof refused without changing prior counters. These exact synthetic memory properties are promising for opt-in pointer catalogs, not an actual new physiological capacity or semantic answer authority. HDC40 tests early source-proven bank reads; exact dictionary remains strong for exact known key.
