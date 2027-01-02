# N9 — независимая причина потери MESH event: первый отказ находится в соме, не в MESH

**Итог:** после второго исходного урока в 12/12 seen prompt×owner первая token presentation перестаёт давать реальные pyramidal spikes **до MESH**, хотя подготовительная физическая траектория ещё содержит 64 source spikes и ветви активны. Эта граница воспроизводится и с distinct consistent cue, поэтому не является одной лишь CA3 коллизией. Нативное документированное продолжение физического окна восстанавливает событие в специально зафиксированных near-threshold состояниях, не при первом отказе и не устойчиво после B.

## Протокол и точная проверка

Текущий исходный pin `4d477f82ddfe4d124420e96aa91950d0c420a498`, 36 проверенных файлов (1 test source audit-only; ранее сохранённые N4/N6/N7/N8 диагностические протоколы отдельно pinned). Три заранее фиксированных новых seed 13511/13513/13517, пары stock-native/stock-consistent, одинаковый initial W по каждой паре, независимые W между seed; tiny 2×32, 9 полностью зарегистрированных токенов, не полный GPT2. Штатный fixed full4, 60 первоначальных A→B уроков, 600 одинаковых физических train ticks; 120 actual teacher positions, 52 eventful (26/60 на режим), никакого GOA/HKB. Cold и после всех 10 уроков замороженный snapshot, 2 исходных seen prompts, cap0/cap2. Всего 264 фактически выполненные first-decision probes, 132 пары, 2,808 реальных тиков (600 train+2,208 reads), точный rollback state/W/RNG/pole bank. Ни одного held или forced EOS/target selection. Это первый естественный шаг той же однолучевой native beam generation и **не** измерение полного содержания или естественного EOS после content.

Пассивно сверены 5,616 активных `pyr.step`→`column.step`→`mesh.integrate` строк (4,416 reads +1,200 train), 179,712 per-cell сравнений действительного `pre-reset V_s`, `theta_eff`, refractory и down state; все валидны и реальные spikes совпадают по источнику. 384 фактических token-window feature gate rows (264 read +120 teacher), source/time + final-zone mask exact. Химия меша, локальные ATP/ADO, release, actual recurrent vs zone winners, branch voltage/activation и все реальные scores сохранены. Никаких искусственных сообщений/событий.

## Хронология на native и consistent одинакова при cap0

На каждом шаге 6 запросов на режим (12 общих):

| После урока | Native реальные события cap0 / cap2 | Consistent cap0 / cap2 |
|---|---:|---:|
| 0 cold | 6/6 / 6/6 | 6/6 / 6/6 |
| 1 | 6/6 / 6/6 | 6/6 / 6/6 |
| 2 | 0/6 / 0/6 | 0/6 / 0/6 |
| 3 | 0/6 / 0/6 | 0/6 / 0/6 |
| 4 | 0/6 / 0/6 | 0/6 / 0/6 |
| 5 | 0/6 / 6/6 | 0/6 / 6/6 |
| 6 | 6/6 / 6/6 | 6/6 / 6/6 |
| 7 | 6/6 / 6/6 | 6/6 / 6/6 |
| 8 | 0/6 / 0/6 | 0/6 / 0/6 |
| 9 | 0/6 / 0/6 | 0/6 / 0/6 |
| 10 | 0/6 / 2/6 | 0/6 / 0/6 |

**84/84** cap0 eventless windows: raw source spikes=0, zone proposal=0, final zone=0. В каждом окне активность ветвей есть (1792 branch activity entries по тикам), recurrent mesh residue 128 cells не является зональным событием. 0 down-latch cells, 0 refractory suprathreshold non-down candidates, no active-column-source loss. Все допустимые somatic comparators subthreshold (наибольший допустимый margin по окнам −1.5076…−.0279 mV). Никакого случая, когда настоящий положительный zonal proposal полностью подавлен recurrent competition, либо когда SLL неверно отказал при положительном final-zone source. Это правильно работающий отказ SLL от recurrent residue; место потери — реальный soma comparator.

## Первый отказ: измеренная цепочка lesson1→lesson2

12/12 owner×prompt теряют событие ровно после второго урока; до него 128 source spikes за четыре token ticks. После второго урока prep ещё успевает выдать 64 source spikes (2 prep ticks, во всех 12 наблюдениях), но в настоящих 4 token ticks нет ни одного. 128/256 comparators eligible, 128 refractory; при этом ни одного refractory supra и никакого down clamp, максимальный eligible margin −1.508…−1.422 mV. Branch input ненулевой. Mean local energy .96459… .96461, local ADO .06952… .06956; это не наблюдаемая ATP down-latch failure.

Для всех 12 переходов в тех же относительных token tick/zone/cell слотах предыдущих 128 spikes: 64 теперь находятся в refractory состоянии (не обязательно supra), 64 остаются eligible, но не испускают. Для этих 64 реально вычисленных eligible silent slots средний measured Δpre_reset V_s −8.216…−8.185 mV, Δeffective theta +.2677…+.2706 mV, Δmargin −8.484…−8.454 mV. Соотношение составляющих указывает преимущественно на изменение somatic voltage, а не только повышение threshold. Это наблюдение по различным обычным состояниям владельца, **не** уникальная причинная атрибуция конкретному conductance/нейромедиатору. Не менять tonic, refractory, порог или состояние вручную.

## Допустимое естественное продолжение (только штатный recovery)

Документированный public `mesh_recovery_extra_windows` (cap0 против фиксированного cap2) использует actual `life.present` без внешней `delivery_experiment`: `recovery_window` возвращает nullcontext при отсутствии этой экспериментальной сессии, сохраняет источник и один native beam, дополнительные окна реальны, stop по final zonal event или non-awake, не по ожидаемому токену. `release_adaptation` не вызван, произвольный sleep/idle/warm не вводился и не квалифицирован здесь. **132/132** exact prefix проверок фактической soma/branch/mesh трассы cap0 vs cap2 до дополнительного окна, +624 реальные дополнительные тики суммарно, это не одинаковый бюджет задержки.

Cap2 восстанавливает 14/84 silent случаев (native8/42, consistent6/42): все 12 после lesson5 на 4 дополнительных тиках (предыдущий best eligible margin −.150…−.028 mV, actual восстановленный +.006…+.035); и 2/6 terminal native13517 после lesson10 на 8 дополнительных тиках (−.267→+.00567 mV, оба EOS). После lesson2,3,4,8,9 и terminal consistent ничего не восстанавливает. Два из 14 восстановленных onset решений — правильный первый target token (consistent `bde` на seed13513 и13517 после lesson5), остальные EOS/нецелевые; это не complete free response и не различительный навык. Общие target-first stock 2+1, cap2 2+3, ни одного разрешения нативной semantic qualification за счёт первого шага.

## Интеграционное решение

Событийный механизм SLL работает по фактическому конечному zonal source, не чинить его подменой recurrent activity. Штатное ограниченное продолжение физиологически легитимно без внешней инъекции и иногда восстанавливает событие в near-threshold режиме, но не достаточное универсальное решение; оно не является arbitrary rest/warm или доказательством содержания. Следующий заранее определённый независимый тест должен проверять **полное** свободное content+earned EOS, два разных target и прежние навыки на fixed checkpoints 5/6/7; без выбора по seed. Не активировать GOA до независимой положительной квалификации. Никаких изменений нативного runtime/HKB/decoder/ASAP.

Воспроизведение: `python -m experiments.knowledge_core_unification.goa_orange_native_event_loss.study --seed SEED --mode MODE`, затем `python -m experiments.knowledge_core_unification.goa_orange_native_event_loss.aggregate 135*.json`. Шесть полных независимых raw `RESULT_*.json.gz` (суммарно ≈11 MB), `SUMMARY.json`, `SOURCE_PINS.json`. CPU Torch 2.8.0, single thread.
Контрактные регрессии N1/N2/N4/N5/N6/N7/N8/N9: 37/37 pytest.
