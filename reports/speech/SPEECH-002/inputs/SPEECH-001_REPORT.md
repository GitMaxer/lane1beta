# SPEECH-001 — baseline и локализация причин

**Дата:** 6 декабря 2026 г.  
**Статус:** `PARTIAL` — диагностика tiny-пути воспроизводима, но рабочий checkpoint не был восстановлен, поэтому baseline полезной генерации на обученных весах отсутствует.  
**Ревизия:** `df89d8169a48a15cf4a89db3bf16c69ca9406140`  
**Объём:** только аудит, адресные тесты и диагностические пробы. Production-код, тесты, веса и checkpoint не редактировались.

## Краткий вывод

В текущей версии токен выбирает единственный Mesh decoder. N-gram-голос выключен принудительно; обычная генерация не проходит через шаблон `I don't have knowledge`. Однако `chat()` имеет явные специализированные маршруты, а запрос о сохранённой истории возвращает ранний эпизодический ответ без запуска декодера. Для Proof of Speech следует вызывать прямой neural path и отдельно отмечать такие bypass-маршруты.

На синтетической tiny-модели `recovery_extra_windows=16` устраняет преждевременную остановку по отсутствию события, но повторяет цикл из четырёх токенов. Это демонстрирует изменение продолжительности траектории, а не полезную речь. Трасса показала ненулевые зональные и Mesh события на большинстве позиций, но один eventless конец траектории сохранился и остановил generation без искусственного токена.

**Что пока нельзя заключить:** не измерены top-1/coverage/NLL на held-out, не восстановлен checkpoint, не выполнен прямой `chat()` на его весах. Поэтому ни полезность генерации, ни поведение обученного организма после текущих изменений этим прогоном не подтверждены.

## Снимок окружения и артефактов

- Python `3.14.6`; PyTorch `2.14.1+cu130`; NumPy `2.5.1`; Windows 10.
- 8 физических / 16 логических CPU-ядер. RTX 1660 Ti, 6 GiB VRAM; CUDA доступна, но все выполненные model probes шли на CPU.
- Память во время пробы менялась примерно от 5.8 до 6.7 GB свободной; выделенные Job Object лимиты были 2.75–3.00 GB. Пиковое использование тестов и tiny probes — 1.48–1.61 GB.
- Обнаружен `Produce/checkpoints/ziwago_v20_candidate_1794861398273957700.pt`, 1,954,794,600 байт, SHA-256 `880acb705fdfaeb437a2f370df445c96c28f8f8576dcbcde4f934bd0bf26dd8b`. Это кандидат от 16 ноября, не подтверждённый как лучший checkpoint после последующих изменений. Схема внутри: core `ziwago.checkpoint.v16.2`, v20 `ziwago.checkpoint.v20.0`.
- GPT-2 assets совпадают с embedded tokenizer hash checkpoint: `d16567cd4d433cc4f5ae8a566e04c9d0f1959e2ca6d43706712a2dad66ba09f5`.
- Полная загрузка не запускалась: осторожный лимит доступной RAM составлял около 3 GB, тогда как построение текущего организма без checkpoint ранее достигало около 3.97 GB. Поднимать лимит выше свободного безопасного бюджета без отдельного замера было бы рискованно. Поэтому в этом отчёте нет результатов поведения checkpoint.
- В ближайшем `v20_training_progress` есть одна завершённая эпоха и 2,111 принятых BPE-токенов, однако указанные hash train/acceptance не совпали с найденными локальными SQuAD manifests. Эти данные не считаются подтверждённым held-out split.
- Git-дерево уже было грязным: 1,710 записей до диагностик; последнее обновление манифеста учитывает исходное загрязнение и новые untracked diagnostic artifacts. Ничего не очищалось.

Полные hashes, версии и текущие значения ресурсов: [`manifest.json`](manifest.json).

## Текущая цепочка генерации и обходы

1. `ZiwagoBiologicalSNNAssistant.chat()` в [`ziwago_assistant.py`](../../../ziwago_assistant.py#L293) сначала маршрутизирует identity/user assertion, episodic history, counterfactual, analogy и multi-hop запросы. Обычная прямая ветка доходит до `genesis.generate_response()` около строки 423. Ветка user-history может вернуть ответ из наблюдённой истории без языкового декодера; identity/teach и counterfactual/analogy — отдельные явные task-маршруты.
2. Обычный neural генератор — [`pure_neural_generate_response()`](../../../ziwago/organism/flat.py#L5319) → `_pure_neural_generate_response_impl()` (около строки 5387). Перед обычным запуском `_pure_neural_generate_response_impl()` принудительно задаёт `ngrams_enabled = False` (строка 5414). То есть legacy-параметр `use_ngrams` не включает n-gram candidate route.
3. Есть ранний episodic-history return около [`flat.py:5424`](../../../ziwago/organism/flat.py#L5424), до neural decoder. В отчёте он считается bypass, а не результатом Proof of Speech.
4. Query/context и адресные источники формируются до Mesh; TDR budget ограничивает retrieval-контекст (текущий `tdr_candidate_budget=128` около `flat.py:2843`), но decoder vocabulary этим shortlist не подменяется.
5. [`_language_token_distribution()`](../../../ziwago/organism/flat.py#L3052) передаёт `decoder_tokens` из `spiking_language_loop.token_ids` в `_language_token_components(..., include_auxiliary_heads=False, output_token_ids=decoder_tokens)` (около строк 3065–3108). Выходные logits берутся из `components["mesh_decoder"]` около строки 3110. В этом production участке нет суммирования retrieval, episodic, n-gram или chemistry logits.
6. Grounding/epistemic оценки на neural path остаются telemetry; в docstring `_pure_neural_generate_response_impl` прямо закреплено, что grounding не отклоняет и не переписывает ответ.

Для воспроизводимого G0 на checkpoint следовало бы использовать прямой neural path с зафиксированными prompts, а `chat()` отдельно отмечать по фактическому `generation_route`. Ни один из этих production маршрутов на checkpoint в данной итерации не запускался.

## F01–F10: сверка с Master Plan

| ID | Текущая оценка | Наблюдение / граница вывода |
|---|---|---|
| F01 | Частично воспроизведено на tiny | Для двух обученных tiny-проходов (`tau_adapt=1 ms` и `300 ms`) было 4/5 eventful token positions и 1/5 eventless; итог обоих — `no_mesh_event`. На первой позиции были 12 зональных спайков, 37 Mesh winners, `raw_spike_norm=1.2233`, `feature_norm=1.0010`. Спайковая цепь жива на этих позициях; точная причина eventless остановки и перенос на checkpoint не установлены. |
| F02 | Формула подтверждена; дизайн не решён | Исходное уравнение использует новый `theta_base` при релаксации старого offset. В искусственном deterministic no-spike шаге `theta_base` сдвинулся −12.639 mV, а offset изменился с +10.000 до +22.564 mV. Offset-preserving вариант отличался на 12.597 mV; он только сравнивался и не принят. Нужен контракт G1, не предположение о баге. |
| F03 | Bounded recovery подтверждён тестами и tiny pair | Default budget 0 выключает recovery. На парном tiny snapshot budget 0 дал 4 токена и `no_mesh_event`; budget 16 использовал 8 дополнительных окон / 32 тика и выдал 8 токенов, завершив по token budget. Получился повтор `[5,3,3,4] × 2`; полезность текста не измерялась. |
| F04 | Forward/credit путь осмотрен; production обучение не измерено | `learn()` пропускает eventless кадр; token error проецируется локально как `weights @ error`; credit проходит через временной encoder и mesh traces. Ручной Jacobian для `F.normalize` совпал с autograd на synthetic smooth tensor (max abs error `5.55e-17`, eps `1e-12`). Это проверяет математику формулы, не реальный target-gradient и не качество обучения. |
| F05 | Статическая формула подтверждена, абляции нет | `CorticalSynapticMesh` задаёт base retention `0.70`; динамический retention ограничен `[0.35,0.92]`, recurrent input складывается из identity и graph компонентов, затем объединяется с текущим победителем. Реальный контрфактический вклад recurrence на checkpoint не измерен. |
| F06 | Surrogate API намеренно не входит в live language path | `ziwago/learning/surrogate.py` содержит функции и явные guards, тесты используют их как инфраструктуру, а production `spiking_language.py` использует hard event masks. `rg` не нашёл вызова surrogate из live языка/организма. Это соответствует текущему инварианту master plan; не свидетельствует, что local credit решает обучение. |
| F07 | Структурный риск не проверен экспериментально | `compute_stimulus_vec64()` (около `flat.py:1937`) строит взвешенную сумму поверхностей. Порядок/отношения отдельно не тестировались в G0. |
| F08 | Recovery suite зелёная; общий focused suite не зелёный | `test_mesh_recovery_dwell.py`: 7/7. `test_v19_spiking_language.py`: 30/32, один failure и один error; причины разобраны ниже. Это не был прогон до/после G0-кода, потому что source-код в G0 не менялся. |
| F09 | Roadmap прочитан, полный спорный backlog не перевалидирован | Текущий `docs/FLAT_OPTIMIZATION_ROADMAP.md` содержит оптимизационные долги. Полный аудит стоимости, длинных контекстов и lexical grounding не входил в этот G0 эксперимент. |
| F10 | Bypass подтверждён статически | При вопросе о наблюдённой истории эпизодический recall возвращает ответ до Mesh decoder. Это корректный memory route, но такие примеры нельзя засчитывать как новую генерацию. |

## Матched-state пробы и численные результаты

Tiny fixture: один synthetic `TokenizedDialogPair`, CPU, seed `20261206`, вопрос `What sensory signals?`, max 8 токенов, candidate vocabulary 17. Это не языковой корпус и не checkpoint.

| Условие | Результат | Ограничение |
|---|---|---|
| recovery budget 0 | IDs `[5,3,3,4]`, 4 emitted tokens, завершение `no_mesh_event`; один terminal eventless position | Нельзя оценивать смысл: target IDs отсутствуют. |
| recovery budget 16 | IDs `[5,3,3,4,5,3,3,4]`, использованы 8 дополнительных окон / 32 дополнительных тика; завершение `token_budget` | Продлевает траекторию, но воспроизводит синтетический цикл. |
| state/weights | одинаковый начальный transaction fingerprint перед обоими условиями; restore после каждого условия точный; `w_projector` неизменен | Это парная tiny-проба, а не beam-order permutation test. |
| tau 1 ms vs 300 ms | оба trained tiny conditions: 4/5 eventful positions, 1/5 eventless, одинаковый finish `no_mesh_event` | Изменение одного tau само по себе не устранило остановку. Нет checkpoint/held-out. |
| ALIF microprobe | текущая no-spike формула совпала с исходным кодом; candidate offset-preserving формула проверена только арифметически | Искусственное состояние нейронов, не checkpoint. |
| normalization Jacobian | ручная формула совпала с autograd: max error `5.55e-17` | Synthetic smooth decoder, без спайков и обучения организма. |

`metrics.jsonl` содержит 15 diagnostic position rows: 13 paired generation positions и 2 first-step probe rows. Все `scored=false`; `target_id`, `rank`, `nll`, wall/RSS/VRAM на token row отсутствуют и представлены `null`. Поэтому held-out coverage для токен-скоринга равна 0; `conditional_nll` и accuracy — `null`, а не ноль. Три диагностические conditions завершились `no_mesh_event` (recovery=0, tau=1 ms, tau=300 ms); у каждой было по одной eventless terminal позиции в своей трассе.

## Тесты и классификация отказов

- `tests/test_mesh_recovery_dwell.py`: **7 passed**, 13.588 s, peak Job memory 1.55 GB, cap 2.80 GB.
- `tests/test_v19_spiking_language.py`: **30 passed, 1 failed, 1 error**, 13.213 s, peak 1.61 GB, cap 2.84 GB.
  - `test_both_real_spikes_and_l5_change_token_scores` — старый тест меняет `combined_spikes` / `combined_l5_drive` на direct `SpikingLanguageLoop.predict()` и ожидает, что они сами изменят token scores. Текущий authoritative путь использует Mesh event frames / `mesh_activity` для cortical features; `combined_l5_drive` не является отдельным выходным логитом. Это расхождение контрактов теста и действующего маршрута; G0 его не переписывал.
  - `test_spiking_learning_uses_shared_counterfactual_error` — тест передаёт `auxiliary_logits`, которого нет в сигнатуре текущего `learn()`. Текущий локальный target error строится из Mesh decoder, без auxiliary token head. Ошибка API-контракта теста; не исправлялась.
- `phase1_spike_event_trace.py`: три локальных tiny conditions; trained tau варианты подробно зафиксированы в summary/trace. Исходная проверка не претендует на production acceptance.
- Начальные вызовы двух диагностических helper scripts завершились `ModuleNotFoundError` из-за import root. Исправлен путь импорта только в локальном diagnostic script; retry прошёл. В production package import shim не добавлялся.
- Recovery-review zip найден. В нём есть patch, отчёт и маленький `repro/` subset, но нет полного исходного checkout. Старый отчёт был на Linux/PyTorch 2.10.0+cpu и содержал 4 recovery tests; независимый replay поверх workspace смешал бы версии, поэтому не выполнялся. Текущие 7 тестов запущены непосредственно на рабочей ревизии.

## Что не закрыто и следующий единственный шаг

1. Не восстановлен candidate checkpoint и не выполнены запрошенные 12–24 prompts. Это главный blocker G0: нет ответа о полезной генерации на реально обученных весах.
2. Нет подтверждённого held-out split, соответственно нет target rank/NLL/coverage и нет честной количественной оценки качества.
3. No-event failure не локализован единственной причиной: eventless frame может быть связан с порогом/ALIF, AHP/metabolic latch, конкуренцией зон или event gating. Только tau сравнивали в паре; это не доказывает её причинность.
4. Не проверены beam-branch permutation, полный train/eval forward parity, повторный запрос, новые/длинные prefixes, а также время/VRAM полного checkpoint restore.
5. Существующий focused test suite содержит 2 несовпадающих контракта; они не должны молча оставаться незамеченными в следующей приёмке.

**Рекомендация:** перед G1/G2 сделать короткий отдельный resource-gated checkpoint smoke на этой же ревизии через стандартный loader, с жёстким лимитом Job Object, сначала одним prompt и без обучения. Если он не помещается под безопасный cap — остановиться и зафиксировать blocker; не обходить limiter. Если помещается, выполнить заранее зафиксированный маленький subset обычных вопросов и только затем выбрать один причинный патч для F01/F02. Сейчас остановка на G0 соблюдена; G1–G8 не запускались.

## Артефакты

- [`manifest.json`](manifest.json) — hashes окружения, tokenizer, checkpoint и source.
- [`metrics.jsonl`](metrics.jsonl), [`trace.json`](trace.json) — диагностические позиции и tiny traces.
- [`tests.log`](tests.log), [`resources.log`](resources.log), [`commands.txt`](commands.txt).
- `diff.patch` отсутствует: ни один source file в рамках SPEECH-001 не менялся.
