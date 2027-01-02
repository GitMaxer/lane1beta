# N7 — конкретная петля «извлечённый CA3 полюс → запись того же полюса» объясняет коллизию

На трёх новых stock-владельцах фактический второй урок немедленно превращает два различных исходных стимула в один CA3 адрес. Более того, обычный writer получает не сырую новую геометрию, а **уже очищенный старый полюс**, поэтому применяет правило merge, а не recruitment. Это не ошибка `GOA`, не отладочная оценка логитов и не доказательство, что один лишь replay/threshold решит всё.

## Точная штатная цепочка

Исходный pin `c60c90897e8197828322e57cdfe5ead85a7dded0`, 29 проверенных файлов (отдельно N4/N6 исходных диагн. протоколов). Tiny HMT14 fixture 2×32, 9 полностью зарегистрированных токенов, не настоящий полный GPT2. Native fallback для коротких фрагментов сохраняет исходные токены `[0,2,4]` и `[1,3,4]` (ни одна буква не проходит фильтр content≥3; fallback использует весь исходный ID набор). `ReadoutMath.clean_up_stimulus_in_ca3_attractor` принимает pole при score≥.12, возвращает **точный** выбранный вектор. Passive shadow на фактических тензорах воспроизвёл 42/42 реальные cleanup calls, включая cold no-poles, не подменяя результат.

Штатная формула `cos*(.30+.25·I(SDR>.0125)) + .60·SDR`, множители salience `1+.15·tanh(salience−1)` и текущая habituation при фактическом weak retrigger. Cosine clamp, IDF-SDR overlap/drive, habituation и ranking определены исходным кодом. В короткой fallback ветви это именно `.12` cleanup gate, а не `.25` отбора содержательных clause.

| Второй урок (3 независимых owner) | Нативно наблюдаемые значения |
|---|---:|
| Raw cosine к текущему единственному полюсу | .4411679208 (3/3) |
| Actual SDR drive | .2705792785 (3/3) |
| Turn relevance до salience | .4049899280 |
| Salience multiplier | 1.0627345…1.0627540 |
| Habituation | 1.0 |
| Actual итоговый score | .43039677… .43040469 |
| Предикат admission | score≥.12, 3/3 pole0 |
| Actual writer dot после очистки | .99999988…1.00000012; 3/3 ≥.985 |

`Flat.train_wave...` после `_prepare_language_query` и `_decoder_query` копирует `memory_query=q_vec.detach().clone()`, передаёт `memory_query_vecs` в `ReadoutBanks.imprint_response_batch_vectorized`, а тот нормализует query и вызывает `_imprint_ca3_pole`. Фактически принятый writer SHA = SHA нормализованной очищенной геометрии 6/6 imprint, включая 3 рождения и 3 merge второго стимула. Merge rule `dot>=.985`; если число полюсов<4096 и dot ниже, native append; иначе при capacity предусмотрена адаптация. Для сырого второго стимула арифметическое условие append выполнено 3/3, **не исполнено**. Реальная запись: банк остаётся 1→1; episode trace `unique→ambiguous` 3/3 (`response` отличен при общем адресе). Не менять threshold и не выполнять raw-write вручную. Это конструктивная локализация первой коллизии на неизменённом runtime.

## Сильнейший допустимый существующий read-only контраст

Три заранее определённых seed 13301/13303/13307, независимые W. Только первые два исходных урока stock-A full4; 6 фактических уроков, никакой альтернативной подготовки во время обучения. После каждого раннего состояния (cold, 1, 2 урока) native и уже существующий официальный `query_preparation_mode='consistent'` проверены на обоих исходных seen prompt. Consistent использует только исходную последовательность входных BPE-векторов, строит фиксированный ordered residual, нормализует сумму с извлечённым pole, для физической подготовки и SLL сохраняет один chosen cue. Порог/CA3 банк/decoder не меняются, два фактических preparatory ticks остаются одинаковыми. `phase/paired` не применялись (нет квалифицированного профиля), `addressed` требует onset receipt (исходный короткий TokenizedDialogPair не выдаёт отдельной адресной authority). `legacy` использует иной prep, `angle_control` специальный контроль. Никаких held.

| После урока | Native: distinct cleanup / query / actual feature / scores | Consistent: distinct cleanup / query / actual feature / scores | Реальные события |
|---|---|---|---|
| Cold | 3/3 / 3/3 / 3/3 / 3/3 | 3/3 / 3/3 / 3/3 / 3/3 | оба режима 6/6 requests eventful, правильных 0/12 |
| 1 | 0/3 / 0/3 / 0/3 / 0/3 | 0/3 / 3/3 / 3/3 / 3/3 | оба режима 6/6 eventful, все empty EOS |
| 2 | 0/3 / 0/3 / 0/3 / 0/3 | 0/3 / 3/3 / 0/3 / 0/3 | оба режима 6/6 no_mesh_event |

После первого урока consistent read-only действительно восстанавливает различимость **реальных decoder features и scores**, а не только внешний vector SHA; реальные spike/tag hashes в парах те же, поэтому это не доказательство различия физической spike траектории. После второго урока сохраняет различимый подготовительный/предъявленный/decoder query (3/3), но все score и feature SHA вновь совпадают вследствие отсутствия событий. Никакого непустого правильного полного ответа ни в одном frozen state. Это read-only контраст со stock-native обучением, не обучение consistent и не доказательство улучшения семантики. 36 reads, 6 обычных уроков, 356 физических тиков (оба режима одинаковые по 148 read ticks, 36 prep ticks каждый; 60 lesson ticks); no GOA/HKB, 42/42 exact cleanup formula, 6/6 exact imprint routes, точный rollback состояния/W/RNG/pole bank.

## Следующий корректный шаг

Публичный текущий `train_wave_with_neuromodulator_reward(..., query_preparation_mode=...)` принимает `consistent`, тот же режим участвует в `pure_neural_generate_response`. Этот существующий source-only механизм потенциально способен передавать distinct cue в обычный memory writer без изменения порога/архитектуры. Отдельно заранее зарегистрированный эксперимент на новых независимых владельцах с matched stock обучением необходим для вывода об acquisition/retention. Не модифицировать runtime и не активировать GOA до независимого положительного discriminative stock gate. Даже устранение адресной коллизии не гарантирует устранение eventless барьера.

Воспроизведение: `python -m experiments.knowledge_core_unification.goa_orange_native_ca3.diagnostic --seed 13301` (также 13303,13307), затем `python -m experiments.knowledge_core_unification.goa_orange_native_ca3.aggregate 133*.json`. Полные фактические данные `RESULTS.json.gz`, summary `SUMMARY.json`, passive observer по actual native return, `test_diagnostic.py` 2/2 (отдельные shadow проверки). CPU Torch 2.8.0, single thread.
