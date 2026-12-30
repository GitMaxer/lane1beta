# G8b — причинное восстановление стёртых identity/quantity признаков

Независимый R8 локализовал точное уничтожение ref-маркеров и количественных BPE на двух реальных native owners: G2 48/48 source-paired ref-only comparisons (24×2), seed3461 ещё60/60 (FIT/CAL/HELD20/20/20) и12/12 mass pairs. Свежий G8 seed3527, 16 точных одна-литеральная-замена пар across6 ref groups (8 ref,8 mass), actual pure full-vocab native read только, ноль teacher targets/обучения. 98/98 свободных наблюдений, 196 real score arrays 50257 positions, 392 физических такта, 2/2 bare/wrapped stock parity, все точные owner/W/tick rollback. Первый launch отказался до первого observation из-за устаревшего pristine owner digest (до BPE preflight). V2 заранее freeze после actual BPE inventory, обе разные owner SHA записаны, same seed/cohort/arms. Raw original failure preserved. 

| Кандидат | Actual distinct pairs q primary/fallback/selected | Distinct real SDR / physical trace / first read / full score | Distinct raw output sequences |
|---|---:|---:|---:|
| stock |0/16|0/16 во всех|0/16|
| exact typed preserve |16/16|16/16 во всех|4/16|
| same-cardinality literal non-protected sham |0/16|0/16 во всех|0/16|

Для всех32 source calls сохранены реальные шесть ранее потерянных BPE sites двух identity refs и mass (primary20→26, fallback18→24 в28 cases /17→23 в4 cases), actual native q и actual SDR используют сохранённые site IDs; в таком же по числу сайтов sham добавлены только другие уже наблюдаемые токены, ни одного защищённого. Sham сам меняет физическую траекторию/score по сравнению с stock во всех32 исходных запросах, но НЕ даёт различия между парой контрастных источников. Значит эффект не просто дополнительные слова/шум, а конкретное восстановление утраченной source информации. Ни одной внешней роли/целевого ответа/искусственного токена.

Медиана ref/mass selected64 unit difference .03626/.03406, maxima .04843/.04933; все всё ещё внутри cosine≥.985 (unit distance ≈.1732 threshold). First actual516D read median .03763/.03893, score distance .01213/.01242. 4/16 разных свободных последовательностей не являются «правильными ответами»: teacher отсутствует. Все64 actual cleanup calls/arm no-match, fresh owner; **никакого доказательства разделения обученной CA3 памяти, приобретения знания или качества**. Сильный причинный результат — информация раньше точно отсутствовала и теперь физически достигает Cortex/Mesh/SLL; нужны отдельные typed salience/адресация и полноценное native learning. Веса ACh short .25 остались штатными. V9 adaptive salience detached контроль не квалифицирован; не включать автоматически.

Точная независимая R9 проверка двух проходов на raw v2 подтверждает все actual delivered IDs/q/SDR, hash физической траектории, все score arrays, dosed sham, source spans, owner/W/tick parity. Полные исходные receipts lossless gzip с index. No changes main/shared/core default; pin runtime e6b2d20 native/training trees byte-identical current Wave5 222ecf8. 
