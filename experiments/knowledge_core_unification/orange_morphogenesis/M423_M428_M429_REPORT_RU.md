# M423, M428–M429: физический пробник выученного оператора и позиционное HMT чтение

## M423 — нативный learned source delta, три независимых Flat 2×128

Реальный GUM/PUD внешний источник (EWT-only обучение и source lease); 6 заранее hash-selected query, 6/6 точных предсказанных полных адресов. Новая source-current boundary `leaf_native_intervention`: проверяет действующий receipt, projection source, canonical before and predicted leaf witness; ровно одна плоскость выбирается по максимальной L2 **без teacher/score**, cap .05 от base cue; stale source запрещает создание action. Это не подменяет HMT2 executed rotation receipt и не даёт разрешения production. HMT3 actual post-temporal base cue фиксирован, но дифференциал меняет pre-physiology input, следовательно не является yet M-only fixed cortical input. 64 зарегистрированных decoder IDs, все scored; target только offline метрика. 294 actual test ticks +192 warm; 18 four-arm probes, 72 arms, 18/18 baseline/sham exact и strict rollback. 3/3 отозванных source actions отвергнуты до физики. У learned 2 qualified /6, orthogonal 2/6, wrong-object 2/6; mean target odd +0.000476, +0.001727, +0.001314 соответственно. Улучшение rank 3/6, 1/6, 2/6; 0 target top1 во всех случаях, learned > wrong по odd только 3/6. Реальный причинный отклик есть, но **специфический семантический выигрыш не доказан**. 1/1 test source plane stale/refusal. Следующий физический gate — rich dendritic receiver при полностью неизменном sensory input.

## M428 — вложенные позиционные Fourier binding/unbinding

Мотивация: [Efficient Hyperdimensional Computing With Spiking Phasors, 2024](https://pubmed.ncbi.nlm.nih.gov/39106467/) — фазовые реализации операций FHRR. Здесь отделяем собственно позиционную обратимость от преимущества конкретной геометрии. Наблюдаемые GUM/PUD multi-piece формы, три seeds, 384 real ordered queries, 50 257 GPT2 source rows каждый. HMT-64 first four original frequencies retained; detached nested 128/256/512 width uses extra frequency planes, deterministic module-local position shifts. Source frame alone authoritative. Equal-width signed random orthogonal binding и unordered sum controls. 384/384 порядок различим phase и random, unordered 0/384; exact phase transport max3.89e−16. Full-vocab strict constituent top1:

| width | phase | random | unordered |
|---|---:|---:|---:|
|64|355/384|354/384|175/384|
|128|384/384|384/384|178/384|
|256|384/384|384/384|174/384|
|512|384/384|384/384|162/384|

Exact positional sparse count field 384/384. Фазовая позиционная структура полезна, но не лучше равнобюджетного random control; 128D выполнила задачу, нет смысла удваивать width вслепую. Никакого native speech результата, 1/1 test nested/rotation.

## M429 — точный weighted positional lookup без lossy projection

Переиспользуем M407 flat postings и M411 palette dictionary, query — integer count field из упорядоченных канонических source addresses с inverse-position shift. Exact full-vocab weighted sum, stable tie order, direct source witness для каждого top-k, stale generation и неверный порядок отказаны. Три seeds×96 queries на реальных multi-piece frames: 14 474 016/14 474 016 row scores и 4608/4608 top16 exact, 288/288 constituent top1. CPU median score direct 9.84–10.05ms, flat .685–.732ms (~13.7–14.4×), palette 4.83–5.01ms. Warm top16 flat 1.54–1.67ms vs palette5.75–5.95ms; flat index ~6.44 MB, palette~3.99 MB. Build flat .059–.096s; palette .011s AFTER archive (archive+restore .63–.67s). Это численный компонент, не end-to-end/energy; 1/1 stale and order test. Для sparse weighted query logical postings предпочтительнее; palette пока экономит память, но не скорость. Следующий шаг — packed palette weighted sparse branch.
