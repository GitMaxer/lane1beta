# Фактический production-контур языковой генерации

Срез проверен 2026-12-09 по рабочему дереву C:\Users\yarma\Desktop\Ziwago18. Production-файлы не изменялись. SHA-256 в конце документа привязывает эту карту к проверенному source.

## Контур в одном потоке

    OrganismCore.generate_response(prompt)
      -> FlatOrganism.pure_neural_generate_response(prompt)
      -> _prepare_language_query(prompt, ...)
      -> autoregressive token loop
      -> _language_token_distribution(q, generated_prefix, position)
      -> _language_token_components(..., include_auxiliary_heads=False)
      -> contextual_cortical_step -> IntegratedOrganism.present(...)
      -> MoECortex.step(...) -> zone event frames + recurrent Mesh activity
      -> SpikingLanguageLoop.cortical_features -> predict (features @ w_projector)
      -> learned decoder vocabulary logits -> token / EOS decision
      -> append selected token to prefix -> next token step

Внешняя точка входа — [organism_core.py](../../../../ziwago/organism_core.py#L773). Она собирает emergent slot bindings и передаёт запрос в pure_neural_generate_response; content_form_fallback явно выключен. Основная генерация и транзакция ошибки находятся в [flat.py](../../../../ziwago/organism/flat.py#L5323) и _pure_neural_generate_response_impl (строка 5387). При исключении динамическое состояние восстанавливается; успешная выбранная траектория сохраняет состояние.

### Формирование Mesh-входа

_language_token_distribution ([flat.py:3056–3243](../../../../ziwago/organism/flat.py#L3056)) получает текущий префикс, считает контекстные подсказки и передаёт их до Mesh. _language_token_components ([flat.py:2493–2841](../../../../ziwago/organism/flat.py#L2493)) формирует 64-мерный query и добавляет в единое входное состояние доступные readout, episodic, TDR, CA3/SWR и BA44/syntax cues. Они не добавляют независимые пост-Mesh logits. TDR ограничивает дорогую работу с контекстом, а не словарь выходного декодера.

Для production-языкового маршрута include_auxiliary_heads=False: SLL получает полный список spiking_language_loop.token_ids, а возвращаемое components["mesh_decoder"] — единственный вектор token logits. Телеметрия прямо указывает direct_token_logit_actuation=False; гиппокамп, TDR, CA3, BA44 и корковый readout входят через состояние Mesh, не суммируются с decoder logits. use_ngrams сохраняется только как legacy-параметр и внутри этого пути принудительно выключен.

### Тики, dwell и кадры

contextual_cortical_step в _language_token_components вызывает IntegratedOrganism.present с текущим token input. Dwell выделяет от 1 до настроенного числа тиков по pre-cortical entropy и синтаксическому минимуму; каждый физический тик проходит IntegratedOrganism.tick и MoE/Mesh. IntegratedOrganism.present собирает упорядоченные zone_event_frames по всему dwell и возвращает их вместе с агрегатами результата ([integrated.py:279–535](../../../../ziwago/organism/integrated.py#L279)). Включённый refractory continuation может добавить один физический тик; это отражается в dwell_telemetry.

В [spiking_language.py:116–224](../../../../ziwago/cortex/spiking_language.py#L116) cortical_features действительно читает все физические кадры, переданные в одном cortical_out: требует возрастающие tick IDs, маскирует кадры без финального зонального источника, проецирует population activity в 256D, адаптивно усредняет в четыре temporal bins и формирует 516 признаков (4×128 pattern + 4 rate). Важная граница: IntegratedOrganism.present передаёт кадры одного текущего dwell. Между token-вызовами предыдущие zone_event_frames в SLL не добавляются. last_spike_raster имеет только telemetry/export-потребителей; cortical_features не читает его как историю.

Следовательно, есть per-token temporal pooling внутри dwell и рекуррентное Mesh-состояние между тиками, но в production SLL нет явного окна последних Mesh-кадров через границы токенов. Ночная лабораторная ветвь window переигрывает последовательность и подаёт последние до четырёх межтокенных физических кадров в SLL. Это более сильный temporal contract, чем production one-dwell view; результаты нельзя выдавать за уже измеренный эффект в полном production decoder.

### Readout, событие и выбор токена

SpikingLanguageLoop.predict ([spiking_language.py:225–260](../../../../ziwago/cortex/spiking_language.py#L225)) сохраняет последний feature vector и считает features @ w_projector[:, token_cols]. Нет отдельной softmax-head поверх другого канала. last_spike_nonzero устанавливается по финальному источнику Mesh (или консервативному source-raster compatibility path); eventless токен не должен превращаться в нулевой argmax. _language_token_distribution проверяет конечность и ширину полного learned vocabulary; при отсутствии Mesh event генерация заканчивается с no_mesh_event.

Для обычного production-пути candidate dict содержит эти decoder logits. Дальше autoregressive loop в [flat.py:4315–4440](../../../../ziwago/organism/flat.py#L4315) выбирает верхнего token candidate, добавляет его к role_state_ids и повторяет шаг с предсказанным префиксом; EOS — выученный token, а не отдельный эвристический EOS-logit. Внешнее VTE/beam-обрамление может оценивать траектории и динамическое состояние, но не создаёт другой язык-logit source. При стандартных beam_width=1, branch_factor=1 ветвление вырождается в один путь.

## Обучающий путь и provenance цели

flat.py:3775–3810 строит response_targets = response_tokens + EOS; для позиции pos prefix = response_targets[:pos] — teacher-forced gold prefix. Сначала вызывается тот же _language_token_components/полный cortical path, затем SpikingLanguageLoop.learn(cortical_out, target_token, ...). Это значит, что цель приходит из внешнего тренировочного примера и не входит в forward feature construction, но sequence training использует gold prefix.

SpikingLanguageLoop.learn ([spiking_language.py:262–480](../../../../ziwago/cortex/spiking_language.py#L262)) закрывает eventless update, строит локальную CE-ошибку, преобразует её в population credit, отправляет апикальный credit и реальные tick eligibility в CorticalSynapticMesh.learn, затем делает локальный projector update. Mesh credit ограничен временным окном и передаёт temporal_credit_denominator=4; химия/пластичность остаются под существующими gates. Это local-rule путь, а не global backprop.

## Что лаборатория выявила для перехода

1. Production сохраняет физические кадры текущего dwell; переносить «все кадры vs последний» как будто их нет было бы ошибкой.
2. Но production SLL не сохраняет явную межтокенную историю событий для следующего readout. Именно такое окно было сильным вариантом ночного forward-теста; нужно проверить его поверх реального production IntegratedOrganism маршрута.
3. История должна иметь отдельный «свежий event текущего токена» gate: старый event не должен маскировать отсутствие нового. На ночных генерациях stale-only emission не наблюдалось (0 случаев), но production-кандидат обязан сохранять этот инвариант.
4. Если историю использовать только в forward, learner и decoder увидят разные представления. Если её включать в learn, надо переносить и валидировать соответствующие tick eligibility/chemistry с корректными IDs и версией весов. Нельзя повторно использовать старые traces после изменения весов без отдельного причинного контракта.
5. Centering пока только lab candidate: mean строится по eventful TRAIN features, применяется и в predict, и в learn; default должен оставаться OFF. Z candidate не имеет воспроизводимого улучшения генерации.

## Проверенные исходники

| Файл | SHA-256 |
|---|---|
| ziwago/organism_core.py | 7c2dd84c72522832985d147941d1d069d4abd8f222cf729acdf25d78ec7f9e77 |
| ziwago/organism/flat.py | eef73e278ae8cd95540399db1662b0805056f5aa09fbfe44a8be743a1fd205ba |
| ziwago/organism/integrated.py | 24928c3a5d5c2fd39860eae50d1ef65cbd60e855f7988fccb83a8e97dbb25302 |
| ziwago/cortex/spiking_language.py | ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4 |
| ziwago/cortex/moe_cortex.py | 491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231 |

Первые и SLL/Mesh hashes совпали с NIGHT source pins на каждом защищённом запуске. Все изменения этой ночи лежат в reports/speech/ZIWAGO-NIGHT-20261208_lab/output; production и checkpoint не менялись.
