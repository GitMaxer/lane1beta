# Wave14 — source-qualified acquisition независимой calibration для недостаточно покрытой области

**Статус:** detached CPU research; действительные HKB/Atlas/Tape записи в искусственно сконструированных мирах, не внешние человеческие источники, не нативный Ziwago, не изменение runtime/defaults/main/multidimensional. Не происходит превращения inferred hypothesis в observed fact.

## Гипотеза и разделение источников

Wave13 выявила, что математически точный локальный TT patch не должен проходить при 6–10 независимых calibration rows (<12). Вместо понижения gate или обучения на held ответах — получить новый независимо квалифицированный опыт именно в недостаточно покрытом пространстве при фиксированном бюджете.

- Выбрать область исключительно по метаданным адресов до обучения, изменений и доступа к held answers: 16 заранее определённых phase×context blocks; минимальное fit count≥24 при cal count<12. Никаких α, ошибок модели или held labels в селекторе. Затем after-drift detector из фактической разности fit α должен найти ровно эту область.
- Образовать unseen address pool, исключив все исходные fit/cal/held **координаты** только ради непересечения. Фиксированным seed до авторства разделить pool на disjoint fit/cal. Passive берёт первые 16 адресов каждого случайного списка; targeted выбирает по 16 внутри области, сначала закрывая недостаточные axis levels, затем pairwise coverage, затем редкие координаты. Tie-break — заранее seeded order.
- Оба плана полностью определены до авторского генерирования новых фактов. Отдельная fixture authority генерирует для выбранных адресов новые уникальные entity identities и независимо seeded поля. Новые fit и cal группы (new-fit-author-red/blue и new-cal-author-red/blue) дискретно отделены от старых источников и held, реальные 3-event histories, 6 receipts на chain. Это независимые **синтетические source author groups**, не внешняя идентификационная проверка.
- В каждом arm одна и та же исходная 480 fit +128 cal структура, физически разные source owners; held-prefix и held-truth отдельны. Авторская структура feature8 либо специально заданная повторяемая условная TT закономерность, либо произвольный hash-derived α в целевой области. После drift обе policy имеют scope abstain. Новый бюджет строго 16 fit+16 cal chains (192 actual receipt writes); no held truth revision/read до окончания независимого model admission обоих arms.
- Все candidates используют 4096 B retained Law cap, ≤8192 B old/new, источник отдельно; локальная коррекция, exact compaction, full cold/warm TT, rule, nearest memo и exact sparse fit-memo. Независимый cal gate MAE≤.008,max≤.035, ≥12 изменённых и известных внешних cal; точное сохранение всех 1920 внешних категориальных входов (включая места отказа), а не только наблюдаемого cal. Известные actual HKB facts доступны независимо от допуска law. Scope-only безопасен при отрицательном результате.

## Acquisition-only ticket: exact source provenance

Passive приобретает часть новых chains **вне** области, поэтому нельзя использовать равенство *всего нового* внешнего корня как будто additions не существует. Вместо ослабления source protection:

1. До записи, при действующей старой capability, приготовить immutable внутренний ticket: exact old State, old feature root/Law identity, журнал, упорядоченный набор raw planned packets, конкретные source IDs, 3 события по 2 источника на каждый предварительно выбранный адрес. Source IDs должны быть совершенно новыми, group, partition и endpoints соответствовать плану.
2. После actual TapeGate source transactions old source/head Entry identities и вся старая history остаются точными; current source keys/head keys, epoch, journal suffix, actual new history/raw receipts обязаны совпасть с ticket. Изменение старого Pin даже при прежнем α или скрытая orphan запись без изменения feature root — отказ. Неполное внесение также не проходит.
3. Independent source-complete tape: каждый старый Chain сохраняется ровно (cell, part, α, receipt proof, group и event IDs); добавленные 32 chains должны быть ровно заранее запланированными, фактически квалифицированными с двумя группами и независимыми entities/partition. Для каждого arm проверены 608/608 прежних chain identities. Сертификат нового Law связывает текущий полный feature root и version; ticket нужен только при transition, не хранится в новом Law. Не внешняя подпись, а trusted in-process immutable authority.
4. Размер transient acquisition ticket (включая старый State/root, shared object accounting и запланированные raw packets) ограничен 2 MB; measured max 401,870 B, old feature root extra отдельно до 36,624 B (пересекающийся метер, не складывать). Full inventory scan и heap accounting входят в измеренное время.

## Замороженные финальные испытания

Четыре fresh worlds 277201,277203 structured; 277207,277209 random. 2 arm each. Селектор не менялся по результатам held. 508 drift receipt writes +1536 acquisition writes +1536 revoke +1536 reacquisition =5116 actual source operations (без начальной загрузки baseline и held truth owners). В каждом arm независимый полный source/rebuild parity проверен до/после drift, actual acquisition, revoke, reacquire. Все 256 новых chains — действительные HKB source observations (1536 receipts); law может отказывать именно в переносе на неизвестные held, а не в чтении существующего факта.

| Seed / regime | До fit/cal в области | Passive после | Targeted после | Held inside passive → targeted |
|---|---:|---:|---:|---:|
| 277201 structured | 24/7 | 26/9 scope | 40/23 local | 0/13 → 13/13 |
| 277203 structured | 24/7 | 24/7 scope | 40/23 local | 0/18 → 18/18 |
| 277207 random | 24/11 | 25/13 scope | 40/27 scope | 0/14 → 0/14 |
| 277209 random | 24/6 | 24/9 scope | 40/22 scope | 0/14 → 0/14 |

- При одинаковом количестве новых реальных receipts targeted повышает median cal coverage с 9 до 23, увеличение pairwise combinations в области median39 вместо7. Обычная пассивная колонизация источников почти не даёт нужной calibration.
- Targeted structured: 31/31 genuinely held inside near-exact (<1e-6 actual field), passive 31/31 отказ, хотя пассивный математический fit уже достаточно точен (MAE 3.0e-8/3.3e-8, независимый cal count9/7). Targeted patch cal MAE 2.49e-8/3.00e-8; 2880 LS-equivalent work против full warm TT 17.11M/18.55M. Full TT сам по себе даёт near-exact cal и укладывается в3909B, но нарушает exact exterior (cal Δ3.29e-7/1.36e-7). Local patch3760B и точный exterior. Не путать LS ratio с общим временем: tournament перебирает все контрольные модели.
- Targeted random после полноценной cal27/22: local MAE .1986/.2253, full TT .1961/.2336, оба далеко от gate; 28/28 held inside отказ. Passive random seed277207 даже при cal13 отказывает из-за MAE .229, а не только количества. Точный sparse fit-memo не выдал ни одной неизвестной cal точки; rule/nearest memo не прошли. Приобретение опыта не доказывает перенос закономерности, если данные непредсказуемы.
- Оба arm/policy: 709/709 actual held outside near-exact, 7680/7680 полных categorical exterior cells/refusal exact; 1536/1536 предыдущих отрицательных feature27/35 запросов без law, никакого разрешения действия. Независимый rule17 имеет точно прежнюю capability identity через все drift/acquisition/revoke/reacquisition (новые events не содержат feature17). Однако исходный rule17 мира 277203 уже приближённый: 174 выданных гипотезы, max field error .01810, 0 near-exact, **одинаковые** в обоих arms; в других трёх мирах 535/535 near-exact. Не выдавать сохранение capability за доказательство идеальной baseline accuracy.
- Revoke всех новых receipts возвращает точно прежний semantic/provenance root, старые capabilities stale из-за version; явный scope-aware reissue прежнего Law. Reacquire тех же источников revision+1 возвращает acquired semantic root, новый provenance/version; явный reissue acquired Law. 8/8 ABA, повторный actual held API даёт идентичный результат; проверено точное равенство всех 2048 categorical predictions/refusals. Никакой автоматической реактивации старого Spec admission.
- Фокусированный реальный HKB тест для добавленных target fields: observed status, 2 независимых Pins, точные текущие веса независимо от наличия law; retyped planned source, неполное внесение, скрытый orphan с неизменившимся feature root, same-value revision старого Pin не принимаются.

## Стоимость при фиксированном бюджете

| Метрика (median 4 мира на arm) | Passive | Targeted |
|---|---:|---:|
| Metadata-only selection | .012 ms | 35.9 ms |
| Независимое synthetic авторство | 9.4 ms | 6.0 ms |
| Actual source/tape acquisition wall | 375.7 ms | 588.5 ms |
| Source only | 338.9 ms | 527.6 ms |
| Tape only | 35.4 ms | 74.1 ms |
| Strict acquisition ticket + heap metering | 1238.8 ms | 1618.1 ms |
| Полный fitting/cal tournament incl proof | 4080.3 ms | 5134.2 ms |
| Retained Law heap | 3746 B | 3749.5 B |
| Temporary source ticket extra heap | 397.5 KB | 373.3 KB |
| Incremental source+Tape authority heap | 2.292 MB | 2.288 MB |

Время при параллельной CPU-нагрузке, не гарантированное ускорение. Acquisition source bytes суммарно688,012 /688,790, почти одинаковый объём. Targeted тратит больше времени на выбор и проверку, но при том же source-count раскрывает структурированный перенос. Strict ticket currently включает full source identity/history validation и обход текущего Python heap для точного метера; это наблюдаемая стоимость полной проверки, не только время hash. Joint old/new max5344 B, retained max3760 B; дополнительная source authority/tape не скрыта в Spec. Remaining bottleneck: уменьшить проверочную стоимость посредством проверяемой incremental source delta без ослабления запрета hidden orphan, и применять targeted acquisition при действительно недостаточном покрытии.

## Воспроизводимость / ограничения

Из корня репозитория (PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1):
- python -m unittest experiments.knowledge_core_unification.purple_hkb_active_calibration_jan01.test_acquisition
- python -m experiments.knowledge_core_unification.purple_hkb_active_calibration_jan01.bench
- python -m experiments.knowledge_core_unification.purple_hkb_active_calibration_jan01.verify_results

3/3 focused, интегрированный dependency suite 162/162. Фокусированные проверки дополнительно подтверждают endpoint/partition metadata preflight (усиление после запуска locked, все реальные планы соответствовали точному составу). Early development 277201 до immutable Atlas ticket подтверждает тот же outcome; не включён в locked таблицу.

**Вывод:** активное приобретение независимых source/cal chains по метаданным поддержки — перспективный механизм для локальной пластичности, не обход calibration. При исправной структуре возвращает 31 настоящую held-context гипотезу, при произвольной структуре сохраняет отказ. Применение в HKB только после строгой qualification источников и проверки фактов; не активировать runtime/default, нет native free speech/EOS/Θ или универсального утверждения об обучении с замороженными глобальными весами.
