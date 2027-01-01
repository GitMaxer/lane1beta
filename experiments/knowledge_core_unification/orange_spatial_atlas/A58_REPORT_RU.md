# A58 — адаптивная локальная геометрия C при равном общем бюджете

В отличие от A23, partition определяется наблюдаемой геометрией двух ключевых ролей: FIT проекция первой главной компоненты и рекурсивный медианный split (2/4 charts), без O. Allocation — фиксированное целое число 64D bands, либо greedy observed count/(assigned+1); малый occupied chart может остаться без полосы и тогда pure-local честно отказывает. В hybrid один глобальный 64D prefix и локальные дополнительные полосы, load weighting 0/.5/1 только CAL. Новая layout не обязана сохранять старые offsets; это отдельная versioned chart. Никакого lookup target или inferred source identity. Три свежих seed11701–3, source EWT TRAIN key-only fit/EWT DEV CAL, GUM/PUD HELD tuple-disjoint, 96 HELD banks per load/seed, actual FP32 C roundtrip, полный 50 257 BPE, 288 queries на cell/noise; дополнительные полосы из canonical source addresses. Варианты одинаковые по общему persistent C real coords, chart metadata отдельно; не одинаковый полный RSS или runtime.

|width/load|global clean / .6|local4 fixed|local4 adaptive|hybrid2 adaptive|hybrid4 adaptive|
|---|---:|---:|---:|---:|---:|
|256/4|288/288|278/274|288/288|278/272|—|
|256/8|275/229|241/206|241/213|270/216|—|
|256/16|124/74|141/71|166/86|139/72|—|
|256/32|21/6|30/12|32/15|20/14|—|
|512/4|288/288|287/285|288/288|288/288|288/288|
|512/8|288/287|288/285|288/288|285/277|271/267|
|512/16|261/206|245/209|274/224|272/214|263/216|
|512/32|119/58|122/72|121/77|127/68|119/59|

Local4 adaptive 512D/load16: 274/288 vs 261 and mean read width165.4 vs512, at .6 noise224 vs206. 256D/load16:166 vs124, mean94.5 vs256. Но 256D/load8 глобальный лучший, load32 все далеко от полного чтения, при low occupancy некоторые charts не имеют полосы. **Никакой универсальной победы**; adapt based on observed load, geometry remains separate from choice of read, source receipt required. Не native, не автономное извлечение ролевой семантики.
