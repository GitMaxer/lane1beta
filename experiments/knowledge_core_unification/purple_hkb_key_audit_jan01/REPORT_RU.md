# PURPLE — точный mutation-key audit HKB / Atlas (волна 7)

**Цель:** убрать временную копию целых touched chart/posting maps из compact
Gate Wave6, сохранить exact source completeness, same-cardinality guard,
source CAS/rollback и provenance. Результат — исследовательский протокол
для настоящих HKB KnowledgeBody, Atlas receipts/index и HKB 256/512D codecs
на независимых синтетических источниках. Не native Ziwago, не обучение Θ,
не доказательство речи/EOS, не runtime/default и не внешняя подпись.

## Механизм

1. **Разрешение физических ключей на одну source operation** (`guard.py`):
   только из актуального parsed Observation и старого receipt-bound row.
   `AuditTracker` принимает реальную запись/удаление исключительно с
   разрешённым logical coordinate: active/source, counts/event,
   postings/(prefix,event), members/(chart,source). Проверяется identity
   текущего actual nested container; произвольный caller-provided список
   изменений не используется. Попытка изменить чужой event/source даже
   внутри разрешённого prefix/chart блокируется до мутации. Ошибка,
   перехваченная самим вызываемым кодом, всё равно помечает batch invalid.
   Top-level nested map/set можно создать только пустым при ранее
   отсутствующем key и удалить только пустым. Замена populated container,
   в том числе с тем же размером/содержанием, запрещена.
2. **Scalar preimage** (`incidence.py`): непосредственно затронутый event
   count на prefix, membership одного source и мощности соответствующих
   контейнеров до операции. После истинного write/revoke применяем
   ожидаемые deltas из старого/нового row, сверяем exact scalar presence,
   counts и lengths. Затем preimage очищается. Полный `set(chart)` и
   `Counter(posting)` больше не копируются. Replay обязан не мутировать
   owner и не дописывать журнал. Compact independent event→actual Pin
   references и cross-context dependent closure сохраняются.
3. **Усиленная строгая Atlas replacement-проверка** (`atlas_audit.py`),
   отсутствовавшая в Wave5/6. Реальный Graph Atlas заменяет whole index
   dict при register/revoke, поэтому простой перехват KnowledgeBody keys
   недостаточен для случайной подмены другого event во время легальной
   записи. Один проход в конце batch проверяет identity всех unchanged
   Atlas index tuples, source/head entries и old history. Changed keys
   получаются из действительных old/new typed Entry, не от кандидата.
   Новый evidence tuple обязан состоять из unchanged old evidence object
   references в прежнем порядке + новых exact Pin/Observation refs последней
   source-ревизии в реальном порядке successful writes. Проверяются точное
   общее количество keys/refs, общий journal/raw history, current entry/head,
   raw/claim SHA, typed parsed receipt и object sharing нового Evidence
   между его индексными keys. Same-cardinality подмена чужого event/edge
   или source head не проходит, даже при unchanged epoch replay.
   **Это честный O(N) identity scan**, не persistent Atlas delta API.
   Полные дубликаты Atlas map, source values или raw packets не создаются.
4. **Atomic rollback**: snapshot actual immutable Atlas map/history refs,
   guarded undo конкретных nested mutations, source root, journal position.
   Новая guard проверяет owner container identities и при accidental
   wholesale replacement восстанавливает первоначальные refs. Exact journal
   payload привязывается к истинному new source receipt/revoke barrier.
   Derived chart cache разрешено очищать при rollback (не source state).
   Обычный in-process trust boundary сохранён; arbitrary Python
   reflection, прямые base-class calls, чужой процесс/поток не считаются
   adversarially sandboxed. Нет внешней подписи, lock/WAL, native action permit.
5. **Опциональная гипотеза first-preimage undo** (`coalesced.py`).
   Вместо одного undo record на каждую мутацию хранятся оригинальные
   preimages каждого physical container object + key один раз. Первоначальный
   nested object и его first values восстанавливаются отдельно, поэтому
   удаление/создание логического container в одной batch операции не теряет
   старую identity. Immutable typed rows и Pin не изменяются in-place.
   Дополнительная экспериментальная вариация, не меняет strict Atlas audit.

## Regression suite

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest \
experiments.knowledge_core_unification.purple_hkb_key_audit_jan01.test_gate \
experiments.knowledge_core_unification.purple_hkb_key_audit_jan01.test_precision \
experiments.knowledge_core_unification.purple_hkb_key_audit_jan01.test_coalesced`

**48/48** (17 прежних issuance regressions + 15 precise + 16 first-undo).
Включены omitted/suppressed true contender, malformed bootstrap Atlas,
foreign/stale/canceled/reordered plan, stock/hybrid/budget layout, old
candidate page tamper, cross-context closure; same-size unrelated event
or source replacement within allowed prefix/chart, populated container
replacement, wrong value at allowed key, swallowed unauthorized attempt,
direct owner map replacement; hidden Atlas event replacement во время
легального register/replay, changed shared edge witness order, unrelated
source Entry replacement, exact source journal payload; multi-revision
и replay одного source в batch, move context + identity с реальным
revision CAS, 38-operation partial CAS. Rollback asserts exact old Atlas
maps/history, owner top/nested container identities, active tuple/Pin,
journal, epoch/raw count, source root identity и subsequent successful CAS.
First-undo дополнительно проверен при destroyed/recreated posting object
в одной транзакции с последующей stale CAS.

## Свежий matched runtime/RSS panel, три независимых реализации

`bench.py`: old Wave5, compact Wave6, strict key Wave7; отдельный
Linux child process на gate/seed (порядок сбалансирован), BLAS 1 thread.
Fresh 270101/270103/270107: 128×256D stock, 512×512D Hybrid, 1024×512D
Hybrid. Девять операций на world: narrow revise, exact replay, отдельный
новый контекст, cross-context conflict и revoke, wide 48-source revise /
revoke / reacquire, отзыв independent context. До narrow и wide — stale
partial CAS. Нет подмены истинного источника.

**27 logical source steps × 3 Gate = 81 exact issued generations.**
На каждый gate 462 source operations, из них 456 genuine receipt mutations
(6 exact replay). 14 766 unchanged descriptor checks из 14 919 total current
slots каждый; на всех шагах identical canonical Merkle root, geometry
generation, independent full source inventory и full directory SHA.
6 intended failed source batches ×3 =18 exact rollback trials, без потери
source/current identity. Не является native semantic retention.

| Aggregate timed phases | Wave5 old | Wave6 compact | Wave7 key |
|---|---:|---:|---:|
| Source CAS + witness, ms | 544 | 615 | 736 |
| Wide source CAS, ms | 362 | 418 | 502 |
| Narrow/context/replay source CAS, ms | 182 | 198 | 234 |
| Total source + refresh + issue, ms | 5 046 | 5 201 | 5 629 |
| Wide total, ms | 3 186 | 3 334 | 3 631 |
| Failed rollback total, ms | 211 | 219 | 203 |

**Tradeoff:** key total +8.2% vs compact, source +19.6%; строгий scan действительно
добавляет работу: до 3075 index keys в данной панели, плюс source/head/history
identity и exact newly issued receipt. Failed rollback суммарно не хуже.
Wall timings включают sampling thread и обычный HKB refresh/issue, не full
diagnostic verification и heap accounting. Нельзя обещать универсальный speedup.

В обычных операциях max precise scalar preimage **6 entries** независимо от
1024 addresses (context/identity move regression ≤12). Compact baseline
копирует до 2048 source IDs в одном chart и 1024 events в shared reverse
posting на этих мирах. Wave7 не копирует эти глобальные множества.
Количество actual tracked mutations в 48-source revision — 432, при этом
allowed coords переустанавливаются по одной source operation.

### Retained bytes и RSS

Используется Wave6 `accounting`: deduplicated retained Python objects
(owner+actual Atlas raw history+journal+cache+geometry+gate), logical wire
replay bounds, не RSS/physical allocator и не restore feature.
1024×512D fresh cold:

| Bytes | Wave5 old | Wave6 compact | Wave7 key |
|---|---:|---:|---:|
| Gate additional heap | 1 794 473 | 535 245 | 535 817 |
| Entire retained heap | 17 556 059 | 16 296 831 | 16 297 431 |
| Entire logical wire | 2 343 529 | 1 881 819 | 1 881 819 |
| Wide revision pending total heap | 18 083 397 | 16 793 300 | 16 794 950 |

Steady compact gain сохраняется (новая tracker metadata +572 B, не
скрытая source cache). Смысл key audit — transient source peak, а не
дополнительное уменьшение основной immutable memory.

RSS sampled /proc/self/statm каждые ~2 ms и перед/после фазы; абсолютный
process high-water через Linux ru_maxrss (включает world build, full
diagnostic scans, numerical allocations). Абсолютные process peak bytes:

| World | old | compact | key |
|---|---:|---:|---:|
| 128 | 50 401 280 | 50 151 424 | 50 163 712 |
| 512 | 73 506 816 | 77 012 992 | 76 615 680 |
| 1024 | 99 950 592 | 102 400 000 | 98 967 552 |

В большинстве wide source phases sampled incremental RSS всего 4096 B,
warm allocator уже держал arenas; max source increment 20 480/8192/8192 B.
**Нет статистически убедительного универсального RSS выигрыша.**
RSS может не отражать освобождённые логические объекты; source peak
проверен отдельно с tracemalloc ниже, не интерпретируется как RSS.

## Отдельная traced allocation panel (не runtime timing)

Новые seeds 270211 (512) и 270213 (1024) с тем же narrow/context/wide
протоколом; traced Python allocations above current baseline. Full
diagnostics and heap accounting are outside measured source phase.
Для 512×512D:

| Source phase | old | compact | key |
|---|---:|---:|---:|
| Failed wide CAS rollback | 639 828 | 465 888 | 385 400 |
| Wide 48-source revise | 635 986 | 456 113 | 383 514 |
| Wide 48-source revoke | 290 705 | 350 545 | 282 742 |
| Wide 48-source reacquire | 627 036 | 437 004 | 390 339 |

Key vs compact reduction 10.7–19.3%; importantly the stricter Atlas audit
does not consume the saved wide preimage in these runs.

Для 1024×512D fresh continuous trace:

| Source phase | old | compact | key |
|---|---:|---:|---:|
| Failed wide CAS rollback | 1 049 793 | 1 092 238 | 944 709 |
| Wide 48-source revise | 958 282 | 1 088 660 | 938 892 |
| Wide 48-source revoke | 535 623 | 661 401 | 534 651 |
| Wide 48-source reacquire | 938 891 | 1 002 085 | 919 237 |

Key vs compact 8.3–19.2% savings; здесь strict key также не хуже old
Wave5 по четырём wide peaks. Обе continuously traced worlds и все три
режима сверены по exact roots/generation/full source SHA (54 additional
issued generations).


## Focused independent 64-source peak ablation

Separate worlds 270313 (512), 270317 (1024), same source operations across
old/compact/key/first undo. Tracemalloc starts freshly before each batch
and stops before full verification, so values not directly comparable
with continuously traced panel above. Actual operation: 64 source
revisions, 64 revokes and 63 valid + final stale CAS. Exact current source
generation/root matched all variants; full verification after every valid
phase. Peak above baseline (B):

| World / source phase | old | compact | key | first |
|---|---:|---:|---:|---:|
| 512 rollback | 782 728 | 864 523 | 818 407 | 784 769 |
| 512 revise | 764 227 | 844 208 | 783 744 | 747 845 |
| 512 revoke | 313 487 | 371 887 | 316 797 | 310 151 |
| 1024 rollback | 1 112 334 | 1 343 022 | 1 221 514 | 1 216 176 |
| 1024 revise | 1 090 294 | 1 240 542 | 1 103 467 | 1 065 161 |
| 1024 revoke | 558 575 | 682 511 | 547 118 | 540 459 |

Compact→key peak falls in all six focused cases (5.3–19.8%); held exact
source roots/generation match across all four modes. Old Wave5 can have
lower rollback/revision peak than key in this cohort; key additionally
audits actual Atlas map transitions.

First-preimage reduces actual tracked 576 mutations→224 unique original
preimages for 64-source revise; 448→256 revoke; 567→222 failed CAS. Compared
with key list-undo, 0.4–4.6% lower traces in six focused cases. Small
increment; alternate candidate only, timing under concurrent trace not
a speed claim. Main result is precise source authorization + strict Atlas
audit with lower transient peaks than compact; not universal lower peak
than old Wave5 on every fixture.

## Integration decision

Keep experiments isolated. The strongest candidate is actual precise
key authorization + strict identity validation; explicitly preserve
full source bootstrap and full candidate directory completeness.
Current Atlas still replaces full index/source/head dicts, so both peak
and runtime retain O(N) source-authority costs. To move toward actual
sublinear source update, expose an immutable trusted Atlas delta API
(path-copy source/index roots and exact changed Evidence refs, atomic
compare-and-swap revision), then prove full-vs-delta parity and stale
index rejection. Until such API is qualified the full identity scan
must not be silently removed. Optional first-preimage rollback can be
considered independently after further stress; no production promotion.
No inferred facts or new behavior authorization from source certification.

Raw evidence: `results_rss.jsonl`, `results_trace.jsonl`,
`results_first_undo.jsonl`, `results_first_controls.jsonl`.
Reproduce `python -m ...bench`, `...bench trace`, `...micro_peak`,
`...micro_peak controls` with `OPENBLAS_NUM_THREADS=1` and
`PYTHONDONTWRITEBYTECODE=1`.


verify_results.py reconciles all raw matched panels: 3 runtime/RSS + 2 continuous trace + 2 focused world groups, **151/151 exact issued generations** across three/four modes, with same roots and full inventory checks where recorded; all 30 intentional runtime/trace rollback identities and 8 focused rollback trials passed.
