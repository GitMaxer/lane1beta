# Аудит BA44 и обучения генерации — 2026-11-19

## Краткий вывод

Проблема генерации в новой версии не сводится к BA44. Текущий BA44 задаёт полезный структурный prior, но не обучается на метках кадров/PUSH/POP. Его вклад ограничен тем, какие слова уже попали в активный банк кандидатов и насколько прочие readout-каналы обучены выбирать их. Это согласуется с пробой свежего организма: на префиксе `The company who's stated goals` рамка готова к закрытию, но SNN-spike sum, L5 norm и `spiking_feature_norm` равны нулю; free-run продолжил `The The The who`. Источник: `docs/V2_HANDOFF.md`, §22; `ba44_current_snn_probe_result_20261119.json`.

## Карта действующего контура

1. **Данные и обучение.** `run_ziwago_v19.py::load_splits` читает выбранный JSONL curriculum. `ZiwagoPureSynapticDialogueOrganismV14.train_wave_with_neuromodulator_reward` проходит gold-ответ по позициям и формирует `prefix = response_targets[:pos]`; контекст BA44 попадает в `_language_token_components`, затем спайковый и PC readout обучаются на целевом следующем токене. Это next-token supervision с teacher forcing. Отдельной потери на синтаксический кадр, правильное открытие/закрытие кадра или восстановление после ошибочного собственного токена в этом контуре не найдено.
2. **Синтаксический prior.** `BA44AttractorSyntaxBridge.snn_frame_context` строит стек по текущим поверхностным токенам, ручным маркерам и data-derived формам/valency; 64D контекст добавляется к запросу TDR и входу cortical readout. `modulate_snn_candidates` добавляет голоса к уже отобранным словам, но не может создать отсутствующий токен.
3. **Кандидаты и выбор.** `ZiwagoPureSynapticDialogueOrganismV14._language_token_distribution` использует TDR budget 128 и затем сумму dendritic, spiking, PC и BA44 оценок. В checkpoint-free probe активный банк содержал 9 кандидатов, и `include` в него входил. Значит, там ошибка была в ранжировании/необученных readout-ах, а не в отсутствии целевого слова в shortlist. Это не переносится автоматически на обученный checkpoint.
4. **Лексическая база.** Marker/pronoun/determiner списки и базовые правила остаются ручными. Для VERB/AUX добавлен train-only prior из UD English EWT: 2 744 поверхности и 300 лемм с транзитивным поведением. Это повышает покрытие форм, но не обучает синтаксический action-head. `initialize_synaptic_connectors` подмешивает векторы триггеров; `learn_bridge_transition` имеет внешний supervised API, но вызова из production training path не найдено.

## Что изменено в BA44

В `ziwago/cognition/language/syntax.py` исправлены два согласованных дефекта:

* При готовом дочернем кадре следующий глагол теперь возвращает управление родителю, если у родителя уже есть субъект **или** предикат. Раньше требовался уже начатый родительский предикат, поэтому в `The company who stated goals include…` матричный `include` оставался внутри уже законченного `who stated goals`.
* Нулевая активность SNN больше не обнуляет явные PUSH/POP подсказки. Для структурных кандидатов действует ограниченный `SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE = 0.25`; semantic/connector votes остаются умножены на измеренный `spike_gate`. Телеметрия показывает настроенный fallback, активность и число структурных кандидатов. Это мягкий голос, не фильтр и не принудительный POP.
* Возвращён штатный вклад protected-core в `ReadoutMath.readout_components`: теперь используется `r.core_readout_gain` (класс задаёт `0.35`), а не локальный литерал `0.0`. Так обученные `w_core_dend_out` снова участвуют в candidate logits. Это сохраняет схему старой версии, где базальный и core readout складывались с коэффициентом `0.35`, и использует управляемый параметр новой версии.
* Добавлен воспроизводимый сборщик [`build_ba44_ud_lexicon.py`](</C:/Users/yarma/Desktop/Ziwago18/tools/build_ba44_ud_lexicon.py:1>) и versioned ресурс [`ud_ewt_verb_lexicon.json`](</C:/Users/yarma/Desktop/Ziwago18/ziwago/cognition/language/assets/ud_ewt_verb_lexicon.json>). Он использует только train split; source SHA-256 и пороги фиксируются в ресурсе и телеметрии.

Динамический free-run после изменений не выполнялся; настоящее восстановление стека и влияние fallback на ответ требуют следующего целевого прогона на обученных весах. Изменения не следует считать подтверждённым улучшением качества генерации.

## Роль обучения и разнообразия знания

Гипотеза владельца подтверждается устройством контура: retrieval/readout выбирает только из известных активных кандидатов. BA44 не может воспроизвести отсутствующий факт или редкую лексему, а верный стек не создаёт нужное слово из ничего.

В `TRAINING_AND_CORPUS_2026-11-16.md` описаны curriculum масштаба 65 875 записей / 1 100 семейств (`language_v19_v9_squadfull`), а также более короткие 603- и 130-записные программы. Доступный локально UD English EWT train содержит 12 544 предложения, 204 579 токенов, 16 654 разных форм и 1 913 `acl:relcl` зависимостей; из их поддеревьев 1 625 не содержат запятой/точки с запятой, максимальная наблюдённая вложенность `acl:relcl` — 4. Lexicon собран только из `data/ud_ewt_2.15/en_ewt-ud-train.conllu` (SHA-256 `a049fc40822e21593ff89ccd0a4b081443f09fae71b61f813c624aa598f6c566`). На held-out `en_ewt-ud-dev.conllu` (25 149 токенов) проверено распознавание поверхностных VERB/AUX:

| Классификатор поверхности | VERB/AUX recall | Неглагольный FPR | Precision |
|---|---:|---:|---:|
| Ручная эвристика | 61.65% (2 635/4 274) | 0.72% | 94.58% |
| Ручная эвристика + UD train lexicon | 83.58% (3 572/4 274) | 0.99% | 94.55% |

Это проверка лексического распознавания, не точности стека или генерации. Текущий `run_ziwago_v19.py` принимает curriculum JSONL и не использует UD dependency labels для обучения BA44.

Следующая обучающая итерация должна добавлять не просто повторы одного предложения, а разнообразные примеры с независимыми семействами: относительные клаузы до/после матричного предиката, без пунктуации, разные аргументные структуры/валентности, вложенность, новые глаголы и контексты знаний. Для синтаксической части UD EWT даёт готовые структурные метки; для генерации фактов нужны содержательные curriculum-записи с provenance. Следует разнести два сигнала: (а) синтаксическая супервизия по UD-структуре, (б) next-token обучение на знаниевых/диалоговых примерах. Free-run и perturbed-prefix оценка нужна отдельно от teacher forcing, иначе рост TF-качества может скрыть дрейф предсказанного префикса.

## Сравнение с main8: перенос оптимизаций

В `Ziwago-main8/train_ziwago_v14_pure_synaptic_dialogue.py` есть `inference_only`, отложенное выделение начальной dendritic bank и `low_memory_inference`, где базовые и protected-core матричные произведения считаются по отдельности. В новой версии эти преимущества по памяти в основном уже покрыты или улучшены:

* `DendriticPlateauMatrixReadout` начинает с нулевой ширины активного словаря (`torch.empty(d_dend, 0)`), а не с резервирования тысяч выходных колонок.
* `ReadoutMath.readout_components` умеет выбирать только TDR `candidate_cols`; генерация ограничивает shortlist бюджетом 128.
* Beam snapshots в `flat.py` передаются с `include_synapse_matrices=False`, чтобы не копировать большие обучающие матрицы на каждом ветвлении.

Поэтому старый 8,192×V полный readout переносить не следует: он дублировал бы current TDR + sparse readout и увеличил бы память. Старый режим раздельного умножения можно повторно использовать только если профиль новой версии покажет, что где-то обходится shortlist и материализуется полный `w_eff`.

## Проверка protected-core readout

В исходном локальном diff `ziwago/cognition/language/parts/readout_math.py` умножение `core`-логитов было заменено на литерал `0.0`, хотя `DendriticPlateauMatrixReadout.core_readout_gain = 0.35` и `ReadoutRegulators` продолжает обновлять `w_core_dend_out`. Причины отключения в документации/логах не нашлось. Вклад восстановлен через существующий `core_readout_gain`, без изменения значения `0.35`. Если это было намеренное исследование-абляция, его следует запускать явным `core_readout_gain=0.0` и отражать в отчёте. Следующий A/B должен отдельно показать `core` contribution, чтобы не приписать его эффект BA44.

## Порядок следующих экспериментов

1. Короткий структурный replay из EWT: проверить закрытие кадра до первого матричного предиката, вложенные кадры и no-comma примеры; затем проверить то же в free-run с trace.
2. На новом checkpoint измерить candidate recall, frame depth/closure, долю нулевых спайков, влияние BA44 on/off и восстановленный `core` contribution отдельно.
3. Подготовить ограниченный curriculum для структурной супервизии из UD с разбиением по документам/семействам и отдельной content-rich генерационной выборкой. Сначала короткий A/B sweep, затем расширение при улучшении held-out free-run и retrieval support.

Большие обучающие прогоны и полную матрицу в рамках этого аудита не запускали.

## Addendum 2026-11-20: connector plasticity is now wired

The statements above describe the code and measurements from 2026-11-19. Since
then, `train_wave_with_neuromodulator_reward(..., training_modules="ba44")`
and the default `joint` scope have been connected to
`BA44AttractorSyntaxBridge.learn_observed_transitions()`. Connector identity is
supervised only from a matching surface in the gold training response. Each
local transition uses up to 8 observed tokens on each side, the paired stimulus
vector, and a learning rate scaled by `f_mod` and the pair's quality hint.
Per-wave telemetry reports the number of updates, mean post-update cosine,
context width, and mean learning rate.

This closes the previous **no production training call** gap for the connector
columns. It does not add frame/PUSH/POP labels, does not train the frame parser,
and has not yet been shown to improve held-out generation. The 2026-11-19
checkpoint-free probe remains a valid negative measurement for its then-current
weights and code; it is not a post-training result for this connector learner.
