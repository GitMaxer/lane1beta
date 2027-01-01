# BLUE — операторный контур поверх существующего HKB, без смены авторитета фактов

Ветка multidimensional-blue, HMT14 baseline 1f7c2c9. Проверены точные
Git blob локального HKB:
- body.py cc22fffdb686f02f3648382c43d9c5b23513f975
- contract.py c13a5cf68d66ebaa5989c11f8b78a0e19bf90292
- example.py 2473fe15cdb7a5c5cc50676dcb8ec1355a14d2d1
- trajectory.py 6b81eab2a402fcb90bae901ba8bf5b8c1e9e5225

Старые пакеты Query v1/v2 определяют cue64/микрозоны, причем v1
использует abs(cue64) как salience; нельзя тихо заменить этот контракт
гипервектором и считать его полноценной геометрией. Новый
`BoundOperatorReader` получает отдельные неизменяемые KnowledgeFrame и g
параллельно с точным старым query. HKB `interact` остается владельцем
триады факт/прогноз/навигация. OperatorInteraction содержит полную
матрицу резонансов как **hypothesis**, не переписывает ответ HKB,
не имеет write/action API. Одно и то же h может читаться при разных
g; source digest и gate digest сохранены отдельно.

Привязка операторного reader к явным наблюдаемым FIT/CAL зависимостям:
- только существующие текущие HKB Frame status observed; exact evidence,
  location/predicate, источник и group pins.
- FIT/CAL группы, source IDs и запросы disjoint. Это доказывает свежесть
  зависимостей, не доказывает, что внешний caller действительно обучил
  операторы на этих данных или что h имеет физическое происхождение.
- конфликт/явное отсутствие/неопределенность источника подавляют
  операторный вывод; неизвестная сущность может иметь только hypothesis;
  неподдерживаемая location и stale criteria отказ. Ревизия или отзыв
  зависимости инвалидирует reader, не требует изменения основного HKB.
- `current(bundle,frame,g)` заново вычисляет exact HKB interaction,
  source/gate digest, выбранные страницы, node digests, ledger и значения.
  Не является подписью под внешним исходом и не разрешает исполнение.
- opt-in cache_dependencies опирается на inspected single-writer Atlas
  owner/epoch контракт, как существующий trajectory.Program.current.
  Cache не хранит ответ, только результат проверки зависимостей в том же
  epoch; новая ревизия требует повторного exact source read; посторонняя
  ревизия может пройти проверку. Не гарантия потокобезопасности.
  Default остаётся прямой проверкой. 

## CPU experiment

Три seed, два количества ссылок FIT+CAL (8/32), две ширины HKB 256/512,
8 страниц с произвольными test matrices (не заявлен learning gain).
На 30 чтениях/панель: 12 обычных; 12 после unrelated revision; 6 после
реальной ревизии relevant dependency. Каждая ветвь читает одинаковый
query/h/g. Всего **360/360** exact parity status/evidence/resonance,
288/288 прежних hypotheses сохранены до ревизии local dependency,
72/72 stale/conflict отказа после неё. 0 физических тактов.

| Dependencies | Width | exact source checks (direct→cached) | median whole HKB+operator read (µs) |
|---:|---:|---:|---:|
|8|256|585→51|2115→1500|
|8|512|585→51|2156→1507|
|32|256|2313→195|6532→4214|
|32|512|2313→195|6481→4196|

Время включает существующий HKB interact, не только arithmetic. Повторные
lookup показывают потенциальный выигрыш на стабильном epoch, при
изменяющемся каждом тике источнике он не гарантирован. Память кэша O(1)
по числу проверок поверх уже сохраняемых полных dependency reads.
Никаких изменений основного HKB, нативного readout, main или multidimensional.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_hkb_bridge
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_hkb_bridge
```
5/5 contract tests, `hkb_bridge_evidence.json.xz` full synthetic receipt.

## Local journal guard for frequent unrelated writes (opt-in)

Epoch cache alone invalidates on every Atlas revision, even outside the
operator dependency location. `journal_locality=True` additionally
inspects the trusted single-writer HKB append-only journal delta, only
when length delta equals Atlas epoch delta and previous status was
verified true. It carries a prior positive check only if no source ID,
query-role-identity postings key, or scope+event dependency is touched.
New competing events and same event across another context can cause
conflict despite unchanged prior source pins: both are explicitly tested.
Any uncertain, relevant, foreign, or epoch-delta mismatch falls back
to exact dependency reads; previous false never carried across an epoch.
This is pinned internal HKB research contract, not a concurrency or
tamper-proof mechanism.

3 fresh synthetic HKB seed × 8/32 dependencies × 40 queries =
240/240 parity across direct, epoch, local journal guards, including
32 unrelated writes per panel, competing event+revoke and cross-context
same-event conflict+revoke. Early unrelated-write median whole-read:
8 deps direct2033µs, epoch2042µs, journal1443µs; 32 deps 6471/6421/4066µs.
Exact dependency checks over complete panels: 870/822/78 and
3462/3270/294 respectively. Journal guard processed 99 entries per size
across three seeds. No qualification as production policy; no native ticks.
`benchmark_hkb_journal.py`, hkb_journal_evidence.json.xz, 6/6 bridge tests.
