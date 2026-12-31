# M11 — generation-bound компактирование source receipts

База Orange `bb983972341545904b095766a1beed537cfede75`, shared Wave15A.
M06 показал реальный >64 KiB internal read frame: вырастали списки
источников, а не само гипермерное вычисление. Увеличение bound только для
generated frames до 4 MiB устранило падение, но не стоимость передачи.

Опциональный `receipt_transport.Table` строится из **текущих активных
Atlas pin receipts** единого shared ExperienceCore. Один immutable
source-receipt table на owner generation. Сериализация внутреннего
generated frame заменяет точные полные pin tuples на короткие индексы
в таблицу; никаких значений/решений/символов из M не заменяет. Получатель
проверяет table digest, текущую owner generation (передаётся
независимо от пакета), range/type индексов, canonical frame SHA и bounded
expansion. Неизвестный или исторический receipt отсутствующий в
current table отклоняется. Старые table/frame нельзя использовать
как текущие после любого изменения owner. `pack_core_read` вызывает
реальный актуальный core и проверяет его поколение; низкоуровневый
`pack` только транспорт и не устанавливает актуальность произвольного
уже сохранённого frame. Декодированный результат не разрешает
execution или fact writes. SHA — локальная целостность, не подпись.

## Два действительных shared-core мира

Seed 2046/2048, две реальные VASA acquisitions, 310 active HKB sources,
12 разных query provenance/view/path outputs на мир (24/24 exact byte
roundtrip). Все исходные frames >64 KiB, около 93.6 KB каждый, все
получены actual Wave15A ExperienceCore.read. Проверка не меняет
фактический query, memory или frozen program.

| Seed | 12 raw frames | raw zlib | rolling zlib (previous 32 KiB dictionary) | table zlib +12 interned zlib frames |
|---|---:|---:|---:|---:|
| 2046 | 1,123,344 B | 496,787 B | 486,619 B | 75,356 B |
| 2048 | 1,123,367 B | 498,063 B | 487,983 B | 75,321 B |

Включая разовую передачу сжатой таблицы 38.6–38.7 KB, **14.91×** меньше
raw bytes или **6.46–6.48×** меньше сильного rolling DEFLATE baseline
(vs previous-current-frame 32KiB dictionary). Средний compressed
interned frame около 3.05 KB, raw interned ~13.4 KB. При одиночном
read таблица не обязательно окупается. Более мощный многокадровый
codec/dictionary, способный удержать все source pins, может получить
сходный эффект. Новая информация не исчезает; 24 exact hashes.

Pack/unpack median 3.06–3.10/2.65 ms CPU (отдельно от zlib и от самого
core read; проверка таблицы включена). Не заявлено ускорение нативного
чтения/физики или снижение RSS; это транспорт byte optimization.
Unit test подтверждает exact restore, stale generation, wrong table,
tag collision, out-of-range/ref replacement, absent foreign source.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.orange_morphogenesis.test_receipt_transport -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_receipt_transport
```

No native activation. Generated output bound remains 4 MiB; external
observation/query input keeps strict 64 KiB.
