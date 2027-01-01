# Wave23B — антисимметричная геометрия физического пути и быстрый Walsh-транспорт

**Граница доказательства:** detached probe на точных исторических CA3 строках реальных обученных одноразовых организмов, не свободная нативная генерация. Новых нативных тактов в этом отчёте нет. Нативный эксперимент с ordered physical history ведётся отдельно. Не смешивать с HMT-6 target-free dose graph или ASTRA predictive Mesh.

## Независимое воспроизведение на физических владельцах

После Wave23A (11801) проверены три **других** ранее физически обученных владельца 11329 / 11333 / 11353 из сохранённых Wave22 receipts. SHA каждой реальной CA3 строки совпадает, возраст/scope source witness сопоставимы; source confidence минимально .98958 (первая проверка .99 отказала до любого измерения; принят фиксированный .95 source criterion, согласующийся с предыдущей GUARD квалификацией). Никаких held-output оптимизаций. По 4 фиксированных разбиения одного владельца; физические row IDs FIT/CAL/HELD не пересекаются; первые/вторые source states — метки независимых наблюдений, не token ID. Equal 64D dimension, θ=.22, unit norm, same ridge budget and CAL selection.

| geometry | 3 владельца, 648 ordered pairs | только CAL-native-correct historical rows, 2 владельца, 384 |
|---|---:|---:|
| static sum | 0 | 0 |
| weighted tangent | 143 | 84 |
| dense wedge | **616** | **357** |
| role-block | 581 | 326 |
| symmetric-angle sham | 0 | 0 |
| factorized, доступ к обеим исходным 64D строкам | **648** | **384** |

11333 не имел достаточных 7 distinct confirmed native rows в каждом состоянии для второй страты: явный отказ. Wedge на полной панели различает обе противоположные формы у 293/324 пар, а weighted 22/324. Вместе с Wave23A: повторительный эффект на 4 физических владельцах, но каждый readout fitted только внутри своего владельца. Сильный factorized lookup с двумя 64D входами остаётся лучше; утверждение о преимуществе HDC вообще было бы неправомерно.

## Сепарабельный антисимметричный оператор

Плотный путь `R·(A⊗B − B⊗A)` имеет 2016 антисимметричных координат до проекции в 64D. Заменяем материализацию локальным determinant channel:
`d_i = (P_i A)(Q_i B) − (P_i B)(Q_i A)`.
Вариант Walsh использует два независимо signed-permuted Hadamard преобразования, сохраняет строгий знак перестановки A/B, затем tangent-normalized rotation вокруг common query `unit(A+B)`. Отдельно проверены dense wedge, rank-2, Walsh-1, Walsh-4, role-block, weighted и symmetric sham; θ и norm совпадают.

4 действительных archived native owners, три новых разбиения на владельца, 594 held ordered pairs. Фиксированный θ=.22 (дополнительный synthetically noisy HELD L2=.1/.25, одинаковая perturbation для всех геометрий, не измерение железа):

| arm | clean | L2 .1 | L2 .25 |
|---|---:|---:|---:|
| weighted | 140 | 133 | 146 |
| dense wedge | 548 | 539 | 464 |
| role-block | 507 | 492 | 440 |
| rank2 wedge | 556 | 543 | 466 |
| **Walsh-1 wedge** | **549** | 537 | **483** |
| Walsh-4 | 550 | 534 | 473 |
| symmetric sham | 0 | 0 | 0 |

Ориентировочная ведущая арифметика projection: dense 133 056 products, Walsh-1 128 products + 1600 adds (не включены common/tangent normalization, перестановки, sign/scaling и memory cost). Не путать оценку арифметики со скоростью. Более высокий угол (.5) помогает простому weighted (349/594 при CAL-only adaptive), но остаётся хуже. Adaptive role-block достигает 557/594 против dense wedge 552/594, поэтому нет универсального победителя и автоактивации. Walsh-1 при фиксированной дозе сохраняет примерно качество dense wedge при существенно меньшем вычислительном ядре.

## Реальная микропроизводительность и безопасная повторная композиция

`wave23_walsh_batch.py`: scalar/direct/cached на **1854** фактических ordered physical pairs, максимальная ошибка 1.67e-16, 1854/1854 reverse различимы, 12/12 stale/forged отказов. Direct batched Walsh быстрее плотной реализации на медиане 5.07× для batch 396–486; для одиночного запроса dense быстрый BLAS выигрывает (Walsh медленнее ~1.59×). Простая projection-cache с полным digest на каждом запросе оказалась **медленнее** direct Walsh: доказательство того, что одной экономии умножений недостаточно.

`wave23_walsh_transaction.py` оптимизирует именно найденный bottleneck: приватные read-only массивы после проверки source/physical bank, проверка всего неизменяемого authority до и после атомарных bundles; результаты публикуются только после второй проверки. При 64 группах ×16 пар: медиана 27.86× против прежней per-request cache, 2.49× против отдельных direct Walsh вызовов, 1.04× против оптимального merged direct. При единичной группе транзакция проигрывает (полная проверка bank не бесплатна). **Exact zero** различие с direct Walsh для всех проверенных transaction outputs, 12/12 дополнительных stale/forged/foreign отказов. Не заявлять ускорение native Cortex/SLL; это измеренная NumPy CPU операция над реальными строками.

Приоритет для инженерии: не создавать дополнительный decoder или oracle. В отдельном нативном тесте использовать уже приобретённые state-compatible historical physical skills, одинаковую actual AB prep/motor/L5/SON, проследить изменение decoder query, сделать native training только на известных cyclic pairs и проверить reversed/unseen pair + natural EOS и удержание отдельных старых навыков. Walsh — перспективная замена dense только после такой нативной квалификации.

## Репродукция

`wave23_geometry_manifest.json`; первый исходный owner receipt в `wave23_select11801_geometry_receipts.json.xz`; остальные оригиналы находятся в `wave22_revision11329_receipts.json.xz`, `wave22_revision11333_receipts.json.xz`, `wave22_local11353_receipts.json.xz`. Распаковать в JSON и передать четырьмя путями `--receipts` в `audit_wave23_walsh_path.py`, `audit_wave23_walsh_batch.py`, `audit_wave23_walsh_transaction.py`. Для `wave23_actual_path_replication.py` передать три Wave22 receipts. NumPy/BLAS 1 thread, same CPU container; никакого GPU и никаких защищённых чекпоинтов.
