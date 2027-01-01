# Dot NKB2 — Structural Coordinate Leasing & Causal Prefix Resonance

**Источник:** `multidimensional@5ea4a3a269727281ff765782e7d5ad7544fd349d` (NKB2 plan Wave23). Все исторические файлы и токенизатор сверены по `SOURCE_PINS.json`. Новые файлы opt-in: Flat/CA3/MoE/SLL/HKB/ZAP/ASAP и исторические CI не изменены. Исследовательский статус, не production enable.

## 1. Что реализовано

`ziwago/memory/native_knowledge_coordinates.py` — новый слой живых типизированных координат **над единственным** NKB1 M. Не новый HKB. 24/24/16 — базовая конфигурация 64 вещественных координат, не 64 плоскости. `RoleAddress` связывает роль, страницу, event, ревизию, хеш страницы и поля; `CoordinateLease` сохраняет точные байты полей, источник, layout/operator-map, scope владельца и epoch контекста. Сборка новой комбинации не приобретает факт и не материализует новую страницу. Батчированный cleanup N×64 — кратковременный буфер, не индекс второй памяти. Неоднозначные близкие роли/одинаковая геометрия с разным происхождением дают отказ. Коррекция страницы и ABA инвалидируют старые адреса, холодный restore требует новых lease; unrelated page сохраняет старые поля, но lease консервативно переиздаётся после любой ревизии M/ZAP.

`CoordinateView.fit_orientation` строит подписанную локальную relation→object displacement-регрессию, rank-r SVD, устойчивую к смене направления; `navigate` предлагает адрес, не утверждает факт. Контекст привязан к точному живому адресу; метрика не переписывает h. Мини-след контекста ограничен ссылками и монотонным временем. `coordinate_session` использует существующий реальный NKB1 port с отдельными lane после CA3, возвращает только observation и не выдаёт `learn_observed`. Нормы, роль, ZAP и операторы исходного ядра сохранены. Физическая авторизация остаётся у native observer; Python issuer и хеши — контракт, не защита от произвольной модификации Python процесса.

После наблюдаемого mixed_CB fallback добавлен `plan_role_read`: выдаёт отдельные маршруты точных активных ролевых полей с адресом исходной страницы, откладывает неактивные/метаболически недоступные роли, планирует только активные pair indices. Никаких дополнительных operator calls или новых страниц. **Планировщик пока не подключён к физическому Window**, не выдаёт receipt и не является новым нативным результатом; отдельная регрессия проверяет лишь его контракт.

## 2. Синтетическая геометрия (НЕ нативный результат)

12 существующих страниц, 96 комбинаций на условие/seed/ширину, каждая из трёх **разных** страниц; 2 seed × 2 ширины × 3 layout × 4 noise × 96 = **4608 оценок** для каждого arm. 256D/512D — ширина целой страницы, не рост числа ролевых координат H64. В обоих размерах H64-группы повторяются: независимых геометрических выборок половина от суммы по двум ширинам. Noise — std независимого покоординатного Gaussian до нормализации, пороги .20/.05 фиксированы, не обучались на held. Одинаковая M для всех arms. Row64/NKB1 full-page recall по определению не могут выдать комбинацию из трёх разных страниц: 0 целых комбинаций не является доказательством лучшего поиска. Сильный независимый factor-top1 уже умеет собрать поля; новый выигрыш здесь — отказ/проверяемость, не максимальная точность.

| H64 | noise | factor-top1 exact / 384 | lease exact | refused | wrong accepted | lease ms/query | factor ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24/24/16 | 0 | 384 | 384 | 0 | 0 | 1.269 | 0.108 |
| 24/24/16 | 0.1 | 384 | 384 | 0 | 0 | 1.217 | 0.104 |
| 24/24/16 | 0.25 | 340 | 316 | 44 | 24 | 1.049 | 0.119 |
| 24/24/16 | 0.5 | 86 | 46 | 234 | 104 | 0.555 | 0.130 |
| 16/32/16 | 0 | 384 | 384 | 0 | 0 | 1.219 | 0.151 |
| 16/32/16 | 0.1 | 384 | 384 | 0 | 0 | 1.277 | 0.159 |
| 16/32/16 | 0.25 | 338 | 312 | 46 | 26 | 1.178 | 0.122 |
| 16/32/16 | 0.5 | 84 | 54 | 230 | 100 | 0.656 | 0.115 |
| 20/20/24 | 0 | 384 | 384 | 0 | 0 | 1.324 | 0.148 |
| 20/20/24 | 0.1 | 384 | 384 | 0 | 0 | 1.124 | 0.166 |
| 20/20/24 | 0.25 | 344 | 312 | 60 | 12 | 0.965 | 0.128 |
| 20/20/24 | 0.5 | 80 | 50 | 218 | 116 | 0.604 | 0.108 |

Фактические FP32 payload 12 страниц: 12 288 B (256D) / 24 576 B (512D), дополнительно controller 292 B, operator-map 2 048 B, page metadata 2 476 B в компактном JSON (не измерение Python heap). Дополнительных долговременных страниц — **0** для всех конфигураций. Временный N×64, ссылки lease, provenance и GOA учтены отдельно от M. Наивный factor-top1 существенно быстрее: цена повторной проверки хешей на данном прототипе видна в таблице; не утверждается ускорение. 20/20/24 при .25 снижает число неправильных выдач ценой отказов, 24/24/16 чуть лучше по exact. Сильный noise .50 всё ещё даёт неправильные выдачи, порог не квалифицирован для автономной истины. Ни один layout не объявлен универсально лучшим.

**Локальная ориентация:** 8 FIT и 8 held пар на seed, не новые неизвестные объекты, а новые направления между уже приобретёнными объектами. Два seed × 2 ширины с повтором одной H64-геометрии. Независимые seed:
- 28461: 8/8 правильных направлений против 4/8 Gram/singular-matched sham; симметрическая близость 8/8 ничьих. W rank 2, 384 B численных коэффициентов + provenance; остаток singular-spectrum 2.48e-08.
- 28463: 8/8 правильных направлений против 3/8 Gram/singular-matched sham; симметрическая близость 8/8 ничьих. W rank 2, 384 B численных коэффициентов + provenance; остаток singular-spectrum 2.48e-08.

## 3. Реальная нативная квалификация Y575 и локализация транспорта

Fresh independent Flat CPU, два исторически положительных фиксированных seed, GPT2 50 257. Это реплика квалификации, не случайная выборка популяции. Точный исходный Y575 lexical chart, FIT-only solver, cap, common first token / distinct second / natural EOS. Никаких held-правок и повторного выбора seed. **После** 4/4 held C — 4×5 парных чтений того же владельца. Все arms сохраняют lexical chart, поэтому отсутствие разрушения ответа не доказывает HKB смысл. Источник получен из актуального `QualifiedPacket`, relation — фиксированная проекция raw field, object/context — typed source address без answer или W. NKB1 bank в этом эксперименте намеренно пуст: не копируем Y575 M. Это только post-CA3 **source-only** транспорт.

| Seed | Статус Y575 | Физ. учение + чтение | Held A/B/C/S | FIT margin min | Source qualification / attempts | Доп. физ. такты |
|---|---|---:|---|---:|---|---:|
| 28461 | complete | 56 + 444 | A 2/4; B 0/4; C 4/4; S 2/4 | 0.0200018 | complete, 20/20 | 280 |
| 28463 | complete | 56 + 388 | A 2/4; B 0/4; C 4/4; S 2/4 | 0.0200021 | complete, 20/20 | 280 |

**Фактически исполнено**: 944 Y575 + 560 source-transport + 100 page/lease smoke = **1604 физических вычислений**. Замороженные чтения реально вычислены и затем откатаны; это не столько committed lifetime clock. Нативное учение и read учитываются раздельно. Времена в следующих таблицах включают проверки/хеширование инструментированного чтения, не чистый latency ядра.

Private runtime snapshot seed 28463: 154911846 bytes, сохранён при точном owner/RNG/clock, cold-restore не проверен, внешний lexical chart отдельно; сам файл не публикуется.

| Seed | Arm | Complete two-content+EOS / attempts (planned 4) | Ticks | Nonzero dose | Sum dose | Score rows | Exact owner rollback | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 28461 | observe | 4/4 | 56 | 0 | 0 | 12 | 4 | 45.23 |
| 28461 | CB | 4/4 | 56 | 96 | 0.788433 | 12 | 4 | 43.25 |
| 28461 | swap_CB | 4/4 | 56 | 96 | 0.788433 | 12 | 4 | 46.17 |
| 28461 | flat | 4/4 | 56 | 96 | 0.788433 | 12 | 4 | 46.07 |
| 28461 | gram_CB | 4/4 | 56 | 96 | 0.788433 | 12 | 4 | 45.89 |
| 28463 | observe | 4/4 | 56 | 0 | 0 | 12 | 4 | 44.92 |
| 28463 | CB | 4/4 | 56 | 96 | 0.917673 | 12 | 4 | 44.55 |
| 28463 | swap_CB | 4/4 | 56 | 96 | 0.917673 | 12 | 4 | 47.26 |
| 28463 | flat | 4/4 | 56 | 96 | 0.917673 | 12 | 4 | 48.81 |
| 28463 | gram_CB | 4/4 | 56 | 96 | 0.917673 | 12 | 4 | 47.71 |

**Решающий контроль:** correct CB vs swap_CB на том же prompt, W, runtime/RNG/clock, одинаковый lexical carrier. Первое окно от общего родителя, 5% допуск фактической дозы **на каждый delivery**. gram_CB сохраняет Gram только канонического H64 (не заявляется неизменность всех TensorSketch пар). Поздние позиции с общим лексическим префиксом, не с утверждением идентичной поздней физиологии.

| Seed | Pairs dose-matched | CA3 same | Distinct afferents / shared | First mesh diff ticks | Decoder input distinct pos 0/1/2 | Correct source vs swap selection |
|---|---:|---:|---:|---:|---|---|
| 28461 | 4/4 | 4 | 28/32 | 0/16 | 0/4; 4/4; 4/4 | 4/4; 4/4; 4/4 same |
| 28463 | 4/4 | 4 | 28/32 | 0/16 | 4/4; 4/4; 4/4 | 4/4; 4/4; 4/4 same |

**Локализация по фактическим 516D координатам SLL.** Pinned `CoincidenceLanguageLoop` (coincidence v1 compact) использует event-grounded afferent trace, history, transition, population и rates (границы 0/64/128/384/512/516); это объясняет, почему одинаковые наблюдаемые Mesh hashes не подразумевают равную decoder row. Из raw `decoder_input` вычислены L2 различия correct-vs-swap по блокам, средние по сопоставимым строкам, не просто число разных хешей. Не утверждаем замер предшествующего D1–D7 напряжения. Существующая штатная SLL может читать afferent, привязанный к фактическому событию, даже когда дискретный spike/mesh pattern не изменился. Это причинная чувствительность native afferent readout, а не доказательство нового различающего дендритного спайкового кода.

| Seed | Position | n | Afferent L2 | History L2 | Transition L2 | Population L2 | Rate L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28461 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| 28461 | 1 | 4 | 0.0524124 | 0.0384331 | 0.0404475 | 6.78463e-08 | 4.65661e-10 |
| 28461 | 2 | 4 | 0.0299384 | 0.0353731 | 0.0400443 | 1.37735e-07 | 0 |
| 28463 | 0 | 4 | 0.0142482 | 0.0142482 | 0.0193293 | 0 | 0 |
| 28463 | 1 | 4 | 0.0142553 | 0.0140893 | 0.0163774 | 1.70056e-08 | 0 |
| 28463 | 2 | 4 | 0.0319375 | 0.0230711 | 0.0320495 | 2.2762e-08 | 0 |

**Независимый offline full-vocabulary replay:** сохранённые фактические W и decoder rows; 0 новых native ticks, никакого FIT, target или учителя. Проверка каждого SHA и argmax на полном словаре; margin = score фактического победителя минус ближайший соперник. Сравнение на общем лексическом префиксе.

| Seed | Pos | n | Mean margin CB | Mean margin source swap | Min margin CB/swap | Mean abs delta | Same winner |
|---|---:|---:|---:|---:|---|---:|---:|
| 28461 | 0 | 4 | 0.0877267 | 0.0877267 | 0.0752807/0.0752807 | 0 | 4/4 |
| 28461 | 1 | 4 | 0.026103 | 0.0288384 | 0.0112481/0.0194774 | 0.00348403 | 4/4 |
| 28461 | 2 | 4 | 0.169467 | 0.168303 | 0.108003/0.105935 | 0.00134623 | 4/4 |
| 28463 | 0 | 4 | 0.239984 | 0.240252 | 0.2048/0.205174 | 0.000267372 | 4/4 |
| 28463 | 1 | 4 | 0.0290013 | 0.0279333 | 0.0233108/0.0212566 | 0.00106794 | 4/4 |
| 28463 | 2 | 4 | 0.158077 | 0.158052 | 0.0633567/0.0614527 | 0.00175585 | 4/4 |

Проверенных offline строк: 28461: 36 (exact_archived_full_vocab_replay), 28463: 36 (exact_archived_full_vocab_replay). При второй позиции mean margin у 28461 **выше при переставленном источнике** (.02884 против .02610), у 28463 наоборот (.02793 против .02900). Во всех парах winner тот же, min margin swap положителен. Следовательно, контраст физически достиг decoder input, но не направлен к одному и тому же правильному лексическому решению; нет доказательства автономной семантической причинности HKB.

Для конкретных фактических числителей и знаменателей по всем контролям см. `aggregate.json/native/*/source_transport/paired_initial` и `paired_prefix`. Суммы L2 и relative-L2 делить на `n`; это не проценты accuracy. Если правильный/переставленный source сигнал различим на второй позиции только после первого совпавшего декодера, это локализация интервала обработки, не доказательство конкретной дендритной ветви или автономного HKB-ответа. Нужен замер локального basal→D1–D7→soma/feature при равной фактической дозе. Все исходные raw rows приватны.

## 4. Реальные HKB страницы и координатный lease (отдельно)

Это Fresh Flat 2×128 без Y575 lexical chart, фактически зарегистрированный словарь 50 257. Приобретение страниц только после штатной native учёбы, `Session.learn_observed` с реально наблюдаемым local spike/Mesh/energy event. Ответы этого smoke не считаются квалификацией речи. `mixed_CB` — новая комбинация, а не утверждение истинности нового сочетания.

| Seed | Статус | Native ticks | Acquisition | Pages | Exact unchanged M | Arm | Page doses | Source fallback doses | Stock-score parity |
|---|---|---:|---|---:|---|---|---:|---:|---|
| 28461 | complete | 50 | {'acquired': 2} | 2 | True | observe | 0 | 0 | True |
| 28461 | complete | 50 | {'acquired': 2} | 2 | True | CB | 4 | 4 | False |
| 28461 | complete | 50 | {'acquired': 2} | 2 | True | flat | 4 | 4 | False |
| 28461 | complete | 50 | {'acquired': 2} | 2 | True | mixed_CB | 1 | 7 | False |
| 28463 | complete | 50 | {'acquired': 2} | 2 | True | observe | 0 | 0 | True |
| 28463 | complete | 50 | {'acquired': 2} | 2 | True | CB | 4 | 4 | False |
| 28463 | complete | 50 | {'acquired': 2} | 2 | True | flat | 4 | 4 | False |
| 28463 | complete | 50 | {'acquired': 2} | 2 | True | mixed_CB | 0 | 8 | False |

Считать source fallback отдельно. Сильный физический контракт — ненулевые page deliveries и точное сохранение M/owner+RNG, а не сам `learned_eos` (немедленный EOS может быть пустым). Не переносить результаты двух режимов в несуществующее совместное доказательство речи от HKB.

## 5. Дальнейшее направление

1. **Role-addressed local transport:** квалифицировать новый planning-only `plan_role_read` на реальном Window: доносить известное точное поле страницы по отдельному lane вместо требования, чтобы вся mixed-комбинация превысила средний page-scoring threshold. Учитывать ZAP/энергию и явный deferred, не форсировать маршрут. Включение только после согласованной проверки с BLUE.
2. **Phase-conditioned causal contrast transport**: связать локальную GOA с реально измеряемым контрастом D1–D7, soma, MESH и SLL. Обучать низкоранговый оператор чувствительности к разности источников только на независимых FIT-парах, сохранить каноническое h, одну M, ZAP и фактическую дозу. Оптимизировать сохранение контраста правильной/переставленной геометрии, а не ответ или логиты словаря; оценивать уже замороженного носителя на held. Измерять первую, вторую и EOS фазы отдельно, а также реальные `MeshVectorFrame`, population/rate и SLL `decoder_input` по границам: локальный feedforward→ветви D1–D7→soma/zone spikes→MESH→SLL. Не считать совпадающий хеш дискретного MESH полным доказательством совпадения всех непрерывных признаков; выделить локальный nullspace контраста при неизменных W и дозе. Не дублировать BLUE ASAP policy/оператор и не увеличивать число native Window искусственно.
3. На квалифицированном положительном owner **убрать только lexical source-chart carrier**, оставив штатный CA3 и W/physics, сравнить observation-only/actual independent HKB carrier/swap/flat/Gram, измерить сохранение правильного suffix и EOS. Из-за потолка текущей панели нельзя утверждать достаточность HKB. Для следующего cold-run отдельно квалифицировать restore полного source/route context — checkpoint физики не даёт полномочия памяти.
4. Оптимизировать batched lease validation одним snapshot read/revision и кешем immutable map-pin; рассмотреть локальный версионированный индекс с provenance вместо повторных сканов, обязательно считать метаданные/временные буферы. Калибровать abstention на независимой noise/cal панели, не менять held. Обсудить с Purple структурную membership/revocation и tombstone, не вводить вторую authority. Автономный обучаемый GOA, полный contextual mini-map и MESH специализация ещё не квалифицированы.

## Воспроизведение

Из pinned checkout с новыми opt-in файлами, однопоточный CPU (Windows `tools/limited_run.py` по AGENTS; Linux `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, строго последовательно), реальный `data/gpt2` с закреплёнными хешами:

```bash
P=experiments.knowledge_core_unification.nkb2_coordinate
python -m $P.verify_inputs --assets /path/to/assets_root
python -m pytest -q tests/test_native_knowledge_core.py tests/test_native_knowledge_coordinates.py experiments/knowledge_core_unification/blue_causal_readout/goa/test_goa_navigation.py
python -m $P.geometry --out /private/geometry.json
python -m $P.receiver --assets /path/to/assets_root --directory /private/native --seed 28461
python -m $P.receiver --assets /path/to/assets_root --directory /private/native --seed 28463 --save-checkpoint
python -m $P.native_smoke --assets /path/to/assets_root --out /private/native/28461-smoke.json --seed 28461
python -m $P.native_smoke --assets /path/to/assets_root --out /private/native/28463-smoke.json --seed 28463
python -m $P.margin_replay --private /private/native --out /private/margins.json
python -m $P.aggregate --private /private/native --geometry /private/geometry.json --margin /private/margins.json --out /private/aggregate.json
```

Регрессии: 19 passed (CPU). Сырые физиологические и генеративные трассы, полные матрицы W и runtime не публикуются. CPU only; GPU, parser, generalization beyond fixed fixtures and a full native HKB acquisition/retention with distinct lexical suffix are **not established**. Отказавшие и незавершённые попытки нельзя приравнивать к нулевой accuracy.
