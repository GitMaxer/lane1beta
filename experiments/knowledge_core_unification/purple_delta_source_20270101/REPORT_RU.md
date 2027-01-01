# Purple: инкрементальная индексация источников и локальная консолидация M

**Detached research / не runtime.** Устраняет прежнее O(N) перестроение
source view и обход всех плиток при каждом изменении. Не меняет Θ,
нативную физиологию, основное HKB и ветки multidimensional/main.

## Механизм

1. Источник разделён на фиксированные независимые shards по tile id.
   Immutable binary Merkle tree: обновление одного shard создаёт только
   O(log T) узлов. Batch path-copy строит общего предка один раз, а не для
   каждой затронутой плитки. Source generation связывает namespace,
   epoch, parent, limits, root, reverse root и touched IDs.
2. Обратный индекс group→живые tile IDs хранится в отдельном 8-битном
   хешированном дереве с collision-safe buckets. Повторный отзыв источника
   идёт только по затронутым плиткам. Это индекс ссылок, не копия значений
   источника. Глобальный отзыв крупной группы закономерно затрагивает все
   её плитки.
3. Точные исходные коэффициенты существуют в первичных receipt rows
   (два независимых свидетельства обязательны). Source read cache хранит
   status, pin и компактный 16 B числовой fingerprint, без точного payload.
   Раздельные raw и witness commitment: чтение проверяет лишь committed
   witness view, запись/консолидация — raw receipts и witness. Подмена кэша
   не проходит. Если испорчены raw bytes без изменения ранее зафиксированного
   свидетельства, читается прежний committed ответ, а следующий write
   к повреждённому shard отклоняется. Это сознательная граница read/write.
   Источник считается доверенным; Merkle hash не является подписью.
4. Delta M проверяет фактическое изменение Merkle листьев против заявленного
   touched list, поэтому пропуск затронутого shard или чужой epoch не
   допускаются. Пересобирается только затронутая плитка, соседние source и M
   плитки сохраняют object identity. Изначально source ограничен
   2^depth плитками (64 в основном тесте), 64 адресами на плитку и 8 группами
   на адрес; deleted/tombstone receipt сохраняет revision constraint.
   Заполнение receipt limit, включая tombstones, приводит к отказу — политика
   архивирования tombstones не реализована.
5. Pair.transact сначала создаёт новый source root, потом новый M,
   публикует только целую пару; исключение в любой стадии оставляет исходную
   неизменяемую пару. Для настоящего параллельного runtime ещё нужен внешний
   CAS authoritative head, это не доказательство lock-free конкурентности.
   Пропущенные поколения, неверный pin/head, чужой namespace отказаны.

## Сравнение full vs delta

Четыре независимых синтетических мира 263101/263103/263107/263109.
В каждом 32 плитки по 48 известных полей (1536 фактов, 3072 source receipts),
512 неизвестных; постоянные, трёхфакторные, случайные и смешанные тайлы.
Один source protocol, exact compact fallback/TT и числовой fingerprint для
обеих стратегий. Full — реальный Ledger/Memory предыдущего Purple
tiered-эксперимента; delta — новое дерево. Один и тот же receipt event
stream, согласование всех актуальных source pins. Timer update включает
source and M, revocation lookup; не включает последующую оценку точности.
Отдельно измерен полный batch read со всеми проверками. Четыре seed
не считать независимыми для разных стратегий (matching).

| Метрика (CPU, медиана) | Full | Delta |
|---|---:|---:|
| Начальная сборка | 81.81 ms | 111.38 ms |
| Локальное изменение / acquisition | 39.79 ms | 1.95 ms |
| Узкий source revoke (1/32 плитка) | 39.82 ms | 1.76 ms |
| Широкий source revoke (32/32) | 19.31 ms | 49.74 ms |
| Полный guarded batch read в локальном цикле | 19.35 ms | 22.28 ms |
| Построение/проверка receipt hashes локально, счётчик | 6144 | 290 |
| Авторитетные записи M локально материализованы | 1536 | 48 |
| Поиск narrow revoke: scanned rows | 3078 | 96 |

У Delta медиана локального update ~20.4× быстрее; narrow revoke ~22.6×.
При wide revoke Delta проигрывает ~2.58×. Полный batch read медленнее ~15.1%
и начальная сборка дороже. Не заявлять универсальное превосходство или
результат нативного организма. Счётчик receipt hashes считает фактические
проверки/расчёт pin на явно учтённых этапах; descriptor sort/JSON/hash
начисляются временем, а не отдельными hash counters. Local update создаёт
7 source nodes + 7 M nodes; доказательство delta посещает 13 узлов, 31/32
неизменённых пар плиток остаются прежними. Wide batch path-copy сократил
создание source nodes 224→64 и M nodes 217→63 относительно последовательных
path updates. Двухдоменный seal сократил read до ~22–24 ms вместо ~37.6 ms
при старой проверке raw receipts в каждом shard; диагностические результаты
не равны окончательной конфигурации.

Проверки: начальные 6144/6144 известных, 2048/2048 неизвестных отказаны
у каждой стратегии. 68 transitions (60 локальных +4 narrow revoke +4 wide
revoke): 98 088/98 088 защищённых старых ответов, 98 124/98 124 актуальных
известных значений; 8 реальных локальных компакций у delta (по 2/мир).
В конце wide revoke 1539 известных до события на мир становятся
uncertain/revoked (никакой выдачи прежнего значения), 0 наблюдаемых.
Full и Delta согласованы по всем pins на каждом переходе.

Память на один мир: 23 424 B deep payload, 118 304 B M directory, 64 B
пустых overlays и 2048 B tile seals; это одинаково для обоих вариантов,
source fingerprint payload 24 576 B. Delta: 64 source nodes, 64 M nodes,
139 reverse nodes, 64 reverse tile memberships. Приблизительный CPython
retained heap (unique objects, включая source и M; MappingProxyType
дикты оценены) 1 871 612 B full против 1 979 326 B delta (~5.76% прирост).
Это не peak working memory, не on-device footprint и не сумма только B
сигналов. Журнал истории всех поколений не сохраняется автоматически;
старые снапшоты могут быть освобождены, если нет обращения к ним.

## Реальный Atlas adapter probe

Отдельно 24 мира 264100–264123 из текущего `bound_world`.
Использованы действительные KnowledgeBody/Atlas red/blue receipts и их
содержимое после независимых регистраций, HKB Memory.acquire/recover и
factual. Adapter связывает source origin fingerprint с новым receipt pin;
доступ к _active является исследовательским, не утверждается готовый
публичный adapter. Начальная точность 1152/1152 известных полей по
действительному HKB; каждый мир содержит 12 × 4 фасеты. Один owner
прошёл шесть реальных Atlas обновлений:

| Событие | Target status | Известные восстановлены в HKB и Delta |
|---|---|---:|
| red исправление | uncertain 4/4 | 1148/1148 |
| blue подтверждение | observed 4/4 | 1152/1152 |
| red отзыв | uncertain 4/4 | 1148/1148 |
| blue отзыв | revoked 4/4 | 1148/1148 |
| red новый объект | uncertain 4/4 | 1148/1148 |
| blue новый объект | observed 4/4 | 1152/1152 |

Остальные 23 владельца остаются прежними объектами в source и M.
На последнем шаге одна реальная локальная консолидация. Эти данные из
настоящих интерфейсов HKB/Atlas, **но сами миры синтетические и согласованные
источники сформированы экспериментом**; никакой нативный свободный ответ,
SLL, Mesh, EOS или реальная биология не проверены.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1
p=experiments.knowledge_core_unification.purple_delta_source_20270101
python -m unittest -q "$p.test_delta"
python -m "$p.bench"
python -m "$p.atlas_probe"
```

9/9 тестов. `results.json` — финальная версия CPU benchmark;
`results_full_read_validation.json` и `results_sequential_paths.json`
— исторические диагностики (до разделения seal/до batch path-copy);
`atlas_results.json` — отдельная HKB/Atlas проверка.
Рекомендация: продолжить испытания с реальным Atlas receipts API, WAL/CAS,
автоматическим выбором full vs delta при широком изменении, устойчивым
архивом старых поколений, ограничением истории и произвольными shard sizes.
Нативный runtime не активировать автоматически.
