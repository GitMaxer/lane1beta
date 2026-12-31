# SYNARCH · Wave16: проверенная интеграция четырёх Colors

База `multidimensional` **eb51130dc2b4e850d366eb85ecd70e866c8a85c8**, финальная CI Wave15C 3/3. Main `e21f0cb24a883749340c5f1c8e00e31f7bf3786c` не тронут. На момент проверки закреплены четыре **новых** источника:

| Ветка | Предыдущий проверенный head | Новый pinned head | Новые отличающиеся пути в свежей дельте |
|---|---|---|---:|
| Blue | be83a2f8 | e6b592aa8cbd8b0f0c02e3a5a53b0909ae53fef9 | 85 |
| Orange | 5cd5d836 | 65f8df423ead21a3607a4c578d1af3034cfdb88e | 76 |
| Purple | 687c7278 | aa8fcd3c0f9d4bd4d15d0f889ae72a41576a95a6 | 91 |
| Yellow | 55b83510 | 271f1d941f390f3c3b035d06648fd5d3ab5fa1d0 | 123 |

Дельты сверены с реальным текущим деревом, а не с merge-base тысяч исторических файлов. Donor package sources, проверки и положительные/отрицательные результаты переносятся как **отдельные исследовательские эталоны** для воспроизводимости. Не включаем их автоматически в нативную физиологию, не заменяем общий owner, не мержим старые ветки целиком. Старые pending архивы и donor-specific workflows остаются у доноров. Все изменения ограничены research tree и отдельной CPU research qualification CI.

## 1. Blue — действительно распределённое вычисление (не просто ширина)

Пакет [blue_distributed_tangent](../blue_distributed_tangent/README_RU.md) подтверждён: все 164 заявленных source pins на исходной базе и 84/84 donor receipt paths byte-exact. Исторический `SOURCE_PINS.json` относится к Wave15B/C до настоящих shared fixes; в Wave16 повторно проверяются совместимые исходники.

**Принять как opt-in reference:** независимые 3 касательных степени на simplex field; ортогональное Walsh-мультиплексирование, строгие layout plans; совместные 1/2-входовые операторы; изучаемые локальные affine manifold/subspace/consensus; exact residual и known masks; координатный поиск по M без требуемого target identity.

Донорские контролируемые панели:
- 1752/1752 точных восстановлений; signal −29%, total signal+directory −17.4%, но сильный flat контроль меньше. Случайная суперпозиция не выигрывает у ортогональной Walsh упаковки.
- Двухвходовые learned laws 80/80, 1280/1280 held compositions; equal-information flat и dense также 1280/1280, однофасетный 0/1280. Независящие данные M после коррекции сохраняются 310/310.
- Adaptive manifold локализует rank8 в24; независимый CAL отказывает ложной структуре; exact residual возвращает реально наблюдаемые данные, не заменяет их “денойзингом”.
- Компилированный path, строгие маски и bounded layout-only индекс. Планы и стоимость не универсальны; сохранение полного журнала даёт намного меньший выигрыш, чем один signal payload.

Wave16 независимая проверка выявила ещё три ошибки допустимого public replace+rehash: CoupledProgram с изменённой permutation даёт иной inferred результат; Chart с удалённым group inventory обходит source-disjoint admission; swapped ManifoldMemory signal превращает точный поиск held-0 в held-1 при самопересчитанном generation. Добавлены fit/compile-only seals для производных Chart/CoupledProgram и проверка выданного validated generation в content search. Новые adversarial tests, nominal donor code preserved except explicit hardening. Первоначальный donor manifest — исторический, новые байты отдельно закреплены в Wave16 path map.

**Не включать:** замена shared AffineMemory/ExperienceCore, универсальное преимущество супервектора, автоматическая типизация неизвестного языка, производство/генерация. Сильный matched sham интересен, но требует физического контроля (см. п. 5).

## 2. Orange — source/role/polarity и условные совместные состояния

Пакет [orange_morphogenesis](../orange_morphogenesis/REPORT_RU.md), M01–M19 сохраняется как изолированный эталон. Из M01–M06 переносим полезные общие контракты и корреляционное чтение, **не создаём второй действующий owner/COW**: текущий ExperienceCore и RevisionMemory уже выполняют эту задачу. M09–M13: source-qualified predicate, отделённая polarity/роль, typed span, generation receipt transport, кандидатные mention bindings.

Проверено исправление M11: нельзя подавать literal чужой/свой source pin вместо table reference, даже с заново рассчитанным frame SHA. M13 архив связывает **историческую идентичность роли**, но сам сенсорный cue остаётся внешне заявленным. В Wave16 restore требует отдельно сохранённый доверенный pin исходного ledger; подменённый lexical/cue код и rehashed envelope не принимаются с прежним доверенным pin. Это не аутентифицирует источник мира и не превращает inferred scope в observed receipt.

M14–M19: независимая агрегация донорских JSON подтверждает 56/56 различимых A/B spike+Mesh, 56/56 exact controls. Но M16: BPE-geometry chart birth **0/24**, 18 fact-only и 6 отказов; M17 bound Mesh63/128 правильных vs sham73/128; M18 48/128 vs54/128. Физическая причинность не означает смысловое преимущество. Не переносим физиологические режимы в default, не выставляем gain/ATP policy.

## 3. Purple — сохраняем отношения и источник, а не только маргинали

[P101](../purple_vsa2_joint_trajectory_p101/REPORT_RU.md) и [P106](../purple_vsa2_experience_joint_p106/REPORT_RU.md) дают полезное расширение shared ExperienceCore: отдельные коррелированные варианты, пакетное чтение той же распределённой M, текущие source facts, проверка всего веточного результата. Сохраняется источник и фиксированная Θ, отказ хотя бы одной положительной ветви не приводит к тихой перенормировке.

P103/P109/P110 — candidate-only typed source/role/scope, отдельная семантическая область от грамматической роли, локально расширяемые страницы: P109 на объявленных marker families 288/288 новых и144/144 сохранённых, тогда как direct теряет136/144; partition2×64 на12 маркерах144/144 вместо0/144 single64. P110 scope добавляется отдельно от role, старые 36/36 role candidate frames unchanged. Это **не** универсальная открытая семантика. Исправлены строгие границы: только целые BPE IDs0…50256, bounded input, действительные revision/CAS, finite numeric states; float/bool aliases теперь отвергаются. Номинальный P109 exact discrete replay на 18 BPE panels, float diagnostics ≤1e−8; P110 exact full JSON replay на трёх seed после hardening.

P105 compact page inverse — optional bulk comparator; P104 overlap уже закрыт более строгим upstream Wave15A. P107 factor screen **не предпочтительнее** scalar search: P111 exact parity32/32, scalar быстрее во всех4 режимах и меньше metadata. P102/P108 scientific NO-GO (сохранены исходники, отказы и результаты для сравнения и зависимостей P103/P109/P110). Ни один нативный механизм не активирован.

## 4. Yellow — экономная точная математика и обучение по свидетельствам

[21 этап Y224–244](../yellow/CYCLE_20261231.md). Сохраняем отдельные исследовательские реализации и воспроизводимые отчёты, не добавляем donor workflow. 
- Batch closed read Y224: 2046 exact ordered reads; 15.01×/28.45× на64, почти нет single-read gain. Y225/Y227 exact Walsh Gram: warm read и компактный lossless triangle; Y238 affine batch 1314 запросов, 815 unique evidence checks. Y240 известные стирания, Y241 явный resilience profile, Y242 детерминированный interleaver с tradeoff, Y243 проверка current witness после восстановления. Ни один формат не заменяет текущий default.
- Y229 recurrent prefix ускоряет длинные composition paths; сама ошибка обучения не исчезает. Y230 D-opt source acquisition в clustered matched panel 355→1423 правильных, 1105→27 ошибок; Y232 независимая uncertainty calibration 3907 correct/1257 wrong→3633/13 (selective); Y235 robust IRLS только при квалификации; Y236 goal-sensitive acquisition и Y237 A→B→AABA с корректировками: новая информация меняется в M, Θ и защищённые B/C остаются точными. Это synthetic evidence, не самообучение native.
- **Не продвигаем:** factor-free CG (18/18 fallback), Y228 search (Y239 подтверждает shared scalar быстрее и меньше), автоматический adaptive stop Y231, hybrid Y233, HC3 как общая гарантия Y234 и безусловную robust fit (Y235 только2/24 role/world certificates). Hidden bias может нарушать confidence при независимых group labels; это не подтверждает истинность источника.

Существенные integrity fixes Wave16: Y225 подмена Walsh sign rows с recalculated digest ранее давала корректно декодированный *чужой* field, теперь rederive exact layout и compile-only seals. Y226/227/238 планы также sealed; Y242 конструктор требует истинную permutation. Y229 prefix и Y232 uncertainty coefficients/covariance ранее оставались current после public replace; теперь derived plans sealed, Y234 robust calibration/score also sealed. Указанные механизмы остаются detached, explicit experimental mode.

## 5. Наш общий интегрированный новый механизм — один owner, совместная корреляционная геометрия

`ExperienceCore.read_alternatives` — явный opt-in API, не замена `read`. P106 выполняет уже квалифицированный batch по фактической общей M; lazy pair из Orange вычисляет 3×3 conditional mixture из **тех же** branch components. Никакого дополнительного owner/памяти, dense D² tensor, target ID или фактической власти. Unknown dependence для двух мягких полей блокирует tensor, за исключением явно независимых full-strength cue facets, причём это model assumption. All-or-none ветки.

Независимый matched benchmark 24/192 entities×256/512D, четыре ordered paths, 6 повторов, **96 exact parity** против single-branch и внешнего генератора, fixed owner pin. На 192×512D медиана batch ~47.4 ms vs по-веточное ~88.9 ms, lazy pair ~0.077 ms; 192×256D 15.2 vs23.7 ms. Противоположные корреляции при одинаковых маргиналях отличаются joint L1=2. Это controlled synthetic knowledge, не полноценное рассуждение о мире.

Shared fixes: полный `Memory.refresh` отвергает повреждённое stale/negative epoch (кроме пустого bootstrap) перед rehash/reuse. Output-only `MAX_READ_BYTES=4MiB` и aggregate caps на nested generated frames; внешний Event/Query сохраняет прежний 64KiB. Реальные тесты и forged controls; не меняется native runtime.

### Новый physical causal control

Blue `Gram-sham` фиксирует всё пространство направлений frozen cue (а не только норму и один угол). Исправлено unequal norm rank: SVD над нормированными directions; tiny-but-distinct cue не исчезает, overflow отказывается. Независимый fresh run на **10103, 10111, 10133, actual Flat 2×128 CPU**, 600 физических тиков, gain0.75 фиксирован до результатов, новый cue set. Сначала FP32 math не проходила строгий Gram gate до тиков; исправлена точная FP64 геометрия перед FP32 native cast, не порог результата. Полный Gram delta ≤6.67e−16 в FP64, ≤3.15e−8 после FP32 cast; span rank4/complement60; exact rollback и source revoke→exact stock 3/3, 256/512D parity. На held:
- Router bound12/12 = sham12/12; Gate8/12 vs7/12.
- **Mesh10/12 vs9/12**, spikes4/12 vs6/12 (по4 отказа), L5 9/12 vs6/12.
- Stock12/12 отказов от различения A/B, одинаковый native input.
Здесь **нет надёжно воспроизведённого специфического преимущества** binding; одна дополнительная Mesh-дискриминация в малом диагностическом наборе не является доказательством обученного смыслового readout. Никакого trainer/decoder обучения, речи, GPU, физического энергопоказателя или default policy.

**Дальше:** source-qualified типизированная память, joint alternatives и acquisition uncertainty — сильный общий фундамент. Приоритетный native шаг: предзарегистрированная обучаемая метаболически дозированная связь HKB→дендриты→Mesh, с whole-Gram sham и flat control, новыми реальными языковыми семьями, causal old/new retention и полноценным генеративным тестом. Не расширять память/силу связи просто для улучшения диагностического балла.


## 6. Итоговая независимая верификация

- Оригинальные donor tests отдельно на Wave15C receiver: Blue54/54, Orange21/21, Purple34/34, Yellow47/47.
- **Финальный интегрированный кандидат:** Blue58/58 (54+4 adversarial/rank), Orange22/22, Purple37/37, Yellow52/52, shared/joint5/5 = **174/174** named methods PASS. Включая production-free derived seals, source/CAS/typed inputs, combined output caps, exact same-owner read path.
- Историческая регрессия base pure688/688, Wave14 239/239, Wave15A39/39, Wave15B38/38, Wave15C6/6 PASS (перекрывающиеся наборы, не складывать с независимыми экспериментами).
- Новый `colors-wave16` CPU CI job запускает именно эти именованные suite; prior pure и native jobs сохранены. 600 native physical ticks — отдельный локальный диагностический эксперимент, не часть pure CI. `WAVE16_PATH_MAP.json` закрепляет каждый изменённый путь и исходный donor blob; догенерированные/hardened blobs отдельно отмечены.
- [joint_knowledge_results.json](joint_knowledge_results.json), [gram_native_results.json](gram_native_results.json); runtime source тот же Wave15C, Torch2.9.1 CPU, NumPy2.3.5. Воспроизведение из корня: `python experiments/knowledge_core_unification/global_merge/wave16_smoke.py`; `python -m experiments.knowledge_core_unification.global_merge.joint_knowledge_benchmark --out /tmp/joint.json`; `python -m experiments.knowledge_core_unification.global_merge.wave16_gram_native --assets <asset-root> --out /tmp/gram.json`. GPT2 asset hashes сверяются runner.

**SYNARCH — research-only; main, native runtime, trainer, default policy unchanged.**
