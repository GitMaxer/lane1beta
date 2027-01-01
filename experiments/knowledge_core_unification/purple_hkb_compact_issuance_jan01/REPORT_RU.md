# PURPLE — компактная инкрементальная полнота HKB, волна 6

**Статус:** экспериментальный протокол на настоящих HKB KnowledgeBody/Graph Atlas
с синтетическими, независимыми source receipts. Не включён в обычный runtime.
Не native Ziwago, не доказательство речи/EOS, обучения Θ или внешней
криптографической аутентификации. Исходная реализация Wave5 сохранена рядом.

## Что удалось убрать

Wave5 хранит одновременно прямые `prefix → event → count`, обратные
`event → prefix → count` и `event → source ids` поверх уже полноценного Atlas.
Необходима **независимая полнота состава источников**, но не отдельная копия всех
адресов и численных фактов.

* `incidence.compact_inventory(owner)` — самостоятельная non-mutating полная
  проверка, пригодная для строгого bootstrap. Сверяет все активные receipts,
  identity текущих Pin/Entry/head, raw SHA, claim SHA, повторный разбор raw,
  точное typed source, принадлежность каждой source к chart. Затем проверяет
  каждый Atlas event и каждый его witness через текущую exact source identity,
  считает локальные пары prefix/event; сверяет значения всех соответствующих
  posting counts, суммарную мощность posting pairs, event counts и членство.
  Не ожидает полноты от одного Atlas event index: отсутствующий/лишний witness,
  event key, source или posting оставляет независимое расхождение мощности либо
  exact receipt. Промежуточный Counter живёт только на одном event. Не сохраняет
  повторные значения, уровни, тексты raw или claim SHA.
* После bootstrap остаётся `event → tuple(existing Pin objects)`. Это ссылки
  на те же самые immutable authority Pin, не копии строк или хешей.
  Отдельного глобального postings/reverse-поля нет.
* Перед каждой легитимной source-операцией под exclusive OwnerGuard фиксируются
  preimage непосредственно затронутых postings и chart members, проверяются
  старые exact Pin identity и независимое членство event. Новый source receipt,
  event closure, ожидаемые counts и membership сравниваются после операции.
  Учитываются другие контексты того же event; адресный набор новых source slots
  вычисляется только из этих источников, а не из предоставленного кандидатом diff.
  Неизменившиеся posting keys имеют сохранённый trusted preimage плюс проверку
  touched sets существующего OwnerGuard. Подложная same-cardinality правка
  touched chart/posting не проходит.
* `directory.py` сохраняет **точно прежний канонический Merkle SHA**:
  компактные immutable slotted nodes, 32-байтный digest вместо hex-str,
  64-bit mask как int и 32-байтный proof вместо текстовых значений.
  При хешировании временно восстанавливается историческое canonical
  представление; batch path-copy сохраняет неизменённые subtree object identities.
  Численные поля не дублируются. Proof остаётся независимо зафиксированным
  источником, а не ссылкой на потенциально изменённый candidate Slot.
* `issuance.Gate` выносит тот же Wave5 CAS в экспериментальную реализацию.
  Все прежние проверки layout/codec, exact changed fields, omitted/suppressed
  contender, stale/foreign/reorder/partial transaction, старые страницы и
  финальный source seal остаются. Повторно использует `OwnerGuard`, typed Plan,
  Issued, receipt CAS и Runtime-independent CompleteSeal.

Честная граница доверия: ранее валидированная source authority, exclusive
in-process guarded mutation и доверенный код Atlas. Защита от случайного
расхождения данных/индекса, подложного кандидата/diff, но не от произвольной
исполняемой Python-рефлексии или подмены самой реализации Atlas. Нет WAL,
межпроцессного lock, внешней подписи, сериализованного восстановления.

## Проверки

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest \
experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.test_compact \
experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.test_inventory \
experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.test_accounting`

**31/31.** Включены 17 предыдущих adversarial issuance случаев, 7 полных
inventory случаев (raw annotation, missing/displaced source/event, membership),
и 7 новых checks: packed root и shared untouched nodes, extra posting,
duplicate witness, displaced chart member, ошибочная легитимная операция
`_touch` с неверным touched posting/chart, пропуск в новом независимом
event cache с последующим корректным source CAS. Проверены Stock, Hybrid и
Budget codecs; query adapter по-прежнему stock only.

## Независимый paired CPU эксперимент

`bench.py` повторяет те же 72 source transactions Wave5 на независимых копиях
всех шести worlds (268301/303/307/309/313/317; 48/192/512 адресов,
256D/512D, stock + Hybrid). Затем новые worlds 269101,269103,269107
(96/512/1024 адресов) с тем же коротким протоколом и 48-source wide revisions,
revocations, reacquisition через действительный next revision CAS.
Порядок paired методов заранее балансируется по seed; запуск один CPU thread;
измерение heap/wire и полная независимая верификация вынесены за таймер.
Время включает source CAS+witness, обычный `Memory.refresh`, issue.
Каждый шаг сверяет exact root SHA двух методов, exact generation (с bytes HKB),
полный свежий `_source_inventory`, `CompleteSeal.issue` и canonical directory SHA.
"Protected" — unchanged source descriptor, не доказательство произвольного
native ответа; отдельный CompleteSeal сверяет существующие фактические поля.

| Панель | Source tx / receipt operations | Exact protected slots | Source CAS/witness Wave5 → compact | Total update/refresh/issue |
|---|---:|---:|---:|---:|
| Те же 72 | 72 / 120 | 18 000 (18 048 total current) | 658 → 532 ms | 10 505 → 10 021 ms |
| Свежие churn | 27 / 462 | 14 460 (14 616 total current) | 727 → 699 ms | 5 739 → 5 580 ms |
| Только 9 wide fresh | 9 / 432 | см. raw | см. raw | 3 371 → 3 308 ms |

99/99 exact source generations; 32 460/32 460 unchanged descriptor checks.
18 paired intentionally failed transactions (36 individual rollback trials)
returned exact current predecessor and allowed later legal source operations.
Total wall-time wins 40/72 standard, 13/27 fresh: **не универсальный speedup**.
Cold full boot time standard 2.854 → 3.069 s (слегка хуже), fresh 1.540 → 1.484 s.
Нельзя утверждать, что compact быстрее на каждом размере/режиме.

## Память: весь бюджет, не только полезный сигнал

`accounting.py` считает retained Python heap уникальных достижимых objects
через `sys.getsizeof`, actual mappingproxy backing dict, dict/list/set/tuple,
instance dict, slots и ndarray data/base. Object identity dedup учитывает
sharing source Pin, source journal/raw, owner, pages, old/new path nodes.
Не включает исполняемый код, Python allocator overhead/RSS и одинаковые
process-global numerical caches. Pending учитывает одновременно старую
сертифицированную geometry и новые страницы/путь. История Atlas, chart cache,
source authority, page data, rollback tracker присутствуют в heap.

"Wire" — явные reconstructible logical payload bytes, не существующий
checkpoint codec: canonical schema + length-framed raw journal and revoke
barriers; page signals and canonical slots; incidence, descriptors, path
digests/topology, page pins. Compact directory имеет 2-byte key length,
canonical key, 8-byte mask, 32-byte proof. Compact event/pin reference
кодируется source_id/revision; typed source claims и Pin reconstruct from
authority journal, не повторяются. Оба wire включают authority историю.
Pending wire дополнительно учитывает candidate geometry новых страниц,
source descriptor changes и новые path-copy nodes. Формат не претендует
на минимальную энтропию или уже реализованный restore.

Репрезентативные cold results (byte counts, одинаковые исходные source states):

| 512D Hybrid | Wave5 | Compact | Δ |
|---|---:|---:|---:|
| Retained gate heap, дополнительный | 1 016 761 | 327 921 | −67.7% |
| **Весь retained heap** (источник+HKB+gate) | 8 902 348 | 8 213 508 | −7.7% |
| Wire incidence | 240 256 | 60 197 | −74.9% |
| Wire source descriptors | 74 053 | 49 042 | −33.8% |
| Wire Merkle digest/topology | 78 325 | 39 765 | −49.2% |
| Wire дополнительный gate | 394 779 | 151 149 | −61.7% |
| **Весь logical wire** | 1 197 283 | 953 653 | −20.3% |

Если только перепаковать старый directory и Merkle digests, не устраняя
двойную incidence, gate wire 394 779 → 331 208 B. То есть основная экономия
не из смены формата хеша, а из общего источника/Pin refs (ещё 180 059 B).
1024×512D fresh: gate heap 1 794 012 → 534 841 B (−70.2%); полный heap
17 555 333 → 16 296 162 B (−7.2%); logical wire 2 342 827 → 1 881 306 B
(−19.7%). При широком churn история не скрывается:

| 1024 fresh | Pending heap, bytes | Steady heap, bytes | Steady wire, bytes |
|---|---:|---:|---:|
| 48-source revision | 18 079 351 → 16 791 595 | 17 883 346 → 16 587 577 | 2 374 381 → 1 912 850 |
| 48-source revoke | 17 982 472 → 16 709 133 | 17 726 189 → 16 475 127 | 2 363 575 → 1 912 001 |
| 48-source reacquire | 18 162 079 → 16 862 675 | 18 109 999 → 16 829 147 | 2 414 052 → 1 952 528 |

## Пиковые allocations: важное отрицательное наблюдение

Отдельный `peak.py` на fresh seed269601 / 512 addresses / 512D Hybrid
с `tracemalloc` (не RSS, не timed cohort). Peak above traced baseline:

| Операция | Wave5 | Compact |
|---|---:|---:|
| Standalone full inventory helper | 902 070 | 160 538 |
| Full cold gate bootstrap | 2 287 674 | 2 326 564 |
| Failed 48-source CAS / rollback | 661 594 | 735 190 |
| Valid 48-source revision, source commit | 642 353 | 712 448 |
| Valid 48-source revoke, source commit | 293 106 | 351 251 |
| Changed page issue after wide revision | 1 940 790 | 1 834 073 |
| Changed page issue after wide revoke | 1 830 564 | 1 723 961 |

Оба rollback возвращают прежний logical wire size (1 197 595 / 953 903 B)
и prior current. Pending logical wire wide revision 1 353 567 → 1 103 983 B,
wide revoke 1 343 584 → 1 104 125 B. Но compact preimage copies touched
chart members/postings в переходной фазе **иногда повышают пиковые
allocations**. Экономия steady heap и transfer не равна ускорению
и не означает меньший peak для каждого update. Общий Atlas при каждом write
всё ещё пересобирает большие mapping containers; Memory.refresh всё ещё
полностью читает часть source inventory. CompleteSeal.issue может дополнительно
вызывать строгий полный inventory helper в интегрированной ветке; цифры boot
из exact локальной базы Wave5, не обещаны для нового root wrapper.

## Решение для объединения

Кандидат к следующему исследовательскому gate, **не** runtime promotion.
Наиболее безопасна отдельная интеграция `compact_inventory` вместо
материализующего полного helper в strict wrapper: такое чтение не требует
exclusive gate. Затем shared factory/versioned codec, чтобы не поддерживать
две копии Gate. Перед внедрением — на новой общей ветке повторить full tests
и независимую native read цепочку. Существующую строгую полную проверку не
отключать. Следующий перспективный шаг: exact mutation key audit поверх
trusted owner transaction вместо полного preimage touched chart/posting,
выявляя same-cardinality replacement и уменьшая transient peaks; либо
иммутабельный Atlas delta API без повторного копирования всей authority map.
Никакой inference/hypothesis не становится source facts.

Raw evidence: `results_standard.jsonl`, `results_fresh.jsonl`,
`results_peak.json`. Запуски
`OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m ...bench`,
`...bench fresh`, `...peak`.
