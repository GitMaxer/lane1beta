# P130 — компактный exact invariant sidecar: сильный zlib baseline

P123 persistent sidecar хранит реальные 64D признаки в
каноническом JSON, source pins и историю читает из одного
HKB owner. P130 проверил lossless упаковку float64 блоков
(IEEE little endian, без понижения точности) + JSON
метаданные + zlib9. Контроль — тот же канонический P123
snapshot, сжатый обычным zlib9, без специальных правил.
Оригинальный snapshot восстановлен побайтно, SHA проверен;
исходная P123 проверка ancestry выполняется как прежде.
Ограниченная распаковка, отказ corrupt/truncated/trailing.

| Seed / cells | Raw JSON, B | zlib9, B | compact, B | Compact decode / zlib |
|---|---:|---:|---:|---:|
| 10467 / 12 | 41 006 | 15 284 | 14 488 | 4.33× |
| 10467 / 48 | 162 505 | 71 931 | 66 061 | 4.04× |
| 10469 / 12 | 41 084 | 15 282 | 14 484 | 4.30× |
| 10469 / 48 | 162 706 | 71 890 | 66 048 | 4.09× |

Два новых actual Flat CPU seed, 4 cohort, 0 физических
тиков. На каждом exact restore, отзыв source и current
invariant route совпадают. Размер дополнительно снижен
на 5.2–8.2% относительно полного zlib (в compact включены
header и digest; у generic baseline измерен raw zlib поток).
Median 20 операций. Цена Python восстановления float→JSON
слишком высока, выигрыш меньше заранее требовавшихся 10%;
**0/4 gates**. Предпочтительнее обычное bounded zlib
с проверкой исходного SHA, не вводить специальный формат.
Native/runtime не изменены и не заявляем сжатие HKB знаний.
