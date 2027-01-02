# D02 — exact observed count ≠ selected witness ≠ full expansion
Отделённый адаптер к **реальному Yellow GY31** (b7e1315460d3fbab580c2c0bac7b44bd8b3cec73; отчёт GY31_REPORT_RU.md, Git blob e28a61b5ff7676b0a24e9626e6a8a702868e49b8). 5 точных Git blobs локально, manifest и проверка Git SHA1; actual HKB Ultimate core из a262b357b862b295c8ecb9396e82ceeb407b2b15, SHA256 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998, actual bind_hkb_read проверяет pinned source и executable. Ни одного изменения pinned source. Это прямой вызов read_factorized_patterns с его независимой проверкой, а не переизобретённый Yellow или public cognitive_menu integration.

## Назначение
Для простой конечной типизированной цепочки/треугольника/квадрата с явным separator размера1/2, покрывающим рёбра, свободные переменные независимы при данном separator assignment:
    count = sum_s product_f |D_f(s)|
Это количество **наблюдаемо совместимых** присваиваний в явно указанных конечных доменах. Нет вывода о глобальной истинности, отрицании, идентичности, HKB proof или праве записи.
- COUNT: только независимо квалифицированное exact число. Не обещает перечисление tuples.
- BLOCKS: complete factor blocks, если отдельный cap blocks/choice_entries позволяет.
- SELECTED: ограниченный явный список tuples; actual source row IDs для совместимых, точные unresolved atoms для тех, что не наблюдались совместимыми. Не отрицание.
- ALL: independently verified полное явное перечисление, только при отдельном cap max_patterns и достаточном общем work budget.
Явные method и qualification обязательны, без автоматического выбора/подмены задачи. Work ledger объединяет extraction, producer, independent verifier, witness и identity, но это logical work units не CPU energy. Отдельно max_count, max_blocks, max_choice_entries, max_selected, PatternBudget.max_patterns/rows/slots. Затраты source verification и независимого исследовательского oracle вне upstream ledger, не скрываются в сообщении о стоимости.

## Фактический parity smoke
Два независимых от исходного benchmark синтетических actual Maps, 8 имён на typed variable, raw Cartesian oracle перебирает все tuples и проверяет каждое ребро по исходным наблюдениям. Dense square: 4 полных двудольных отношения, 8^4=4096 tuples, 64 factor blocks. Sparse triangle: по две возможные цели (self index или +1 mod8), цикл допускает только 8 совпадающих индексов, 8 blocks. 
24 вызова (12 на сценарий). Полное расширение 4 104. Exact count, block membership, selected witnesses и полный список с точными row IDs сверены с oracle. 
| equal count-only purpose | dense square 4096 | sparse triangle 8 |
|---|---:|---:|
| adaptive separator + independent support_keys | 10 395 | 2 092 |
| separator + full Cartesian verifier | 10 359 | 2 156 |
| exact enumerate + independent verifier | 32 815 | 2 454 |
| independent streaming hash | 50 758 | 2 503 |
| selected output (1 square/2 triangle) | 10 487 | 2 182 |
| block list | 22 107 | 2 268 |
| full expansion | 370 331 | 2 612 |

Все значения — actual charged logical work units, не ускорение всего организма/CPU. На dense квадрате count дешевле перечисления; support_keys в этом плотном маленьком случае чуть дороже full Cartesian (fallback overhead), а sparse triangle наоборот. Два fixture не квалифицируют universal selector; более широкий GY31 report содержит sparse negatives. Не сравниваем count-only с full expansion как одну задачу.

## Fail closed
Pattern output cap1 при требовании ALL: count_complete_expansion_deferred, сохраняются точный count4096/8 и verified blocks, пустой expanded_patterns, expansion_independently_verified=False. Block cap0 при BLOCKS: count_complete_blocks_deferred, exact count сохранён, блоков 0 и independent block verification false. Max_count на единицу ниже exact → no count, work cap4 → no count; stale scope/revision → refused no current pin/no count. В sparse triangle selected bad tuple возвращает not_observed_compatible_in_declared_domain и unresolved atoms; это не утверждение, что связи не существует. Функциональный конфликт вне source filter не скрывается: exact count0 в отдельном контрольном fixture. Wrong owner, wrong purpose, missing selected inventory отказаны.
4/4 тестов (в одном повторно все24 parity calls). Ни одна проверка не претендует на production HKB/native execution. Отдельные семантики результата должны остаться в GOA dispatch: exact count можно выдать пользователю/дальнейшему вычислению при отказе развёртки, но нельзя превращать его в полный proof/свидетельство.

## Repro
    OPENBLAS_NUM_THREADS=1 python factored_count_demo.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v test_factored_count_adapter
    sha256sum -c D02_SHA256SUMS

factored_count_receipts.json хранит фактические статусы, разложение стоимости, selected witnesses, verified flags, count, block/expansion sizes; raw complete assignment set проверяется в запуске, не хранится как новая HKB.
