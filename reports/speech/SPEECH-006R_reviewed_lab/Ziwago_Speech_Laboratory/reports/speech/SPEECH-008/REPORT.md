# SPEECH-008 — G3.1 Mathematical Credit Assignment

**Результат:** `PARTIAL / BLOCKED_BY_DIAGNOSTIC_RUNNER`  
**SPEECH-008 protected model-job:** один запуск выполнен; повтор запрещён.  
**SPEECH-009:** не начинался.

## Краткий вывод

Независимый математический эталон подтверждает пропущенный Jacobian L2-нормализации. В изолированной копии `SpikingLanguageLoop.learn()` реализован opt-in VJP

\[
g_z = \frac{g_y-y(y^\top g_y)}{\lVert z\rVert},\qquad y=\frac{z}{\lVert z\rVert}.
\]

Патч имеет class-level `normalization_credit_enabled = False`, не создаёт persistent/checkpoint-поля и не меняет forward. Он применён только в reviewed laboratory; production-файл остался с исходным SHA-256 `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.

Runtime-эксперимент не завершил проверку `learn`: SLL импортировался на CPU, `predict()` и сравнение logits/features с float64 reference прошли до вызова диагностического helper. Затем единственный Job Object job остановился с `NameError: rate_bins is not defined` внутри harness `analytical_credit()` — до `SpikingLanguageLoop.learn()`. Исправление helper сохранено в текущем runner, точная версия неудачной попытки заархивирована. По условию SPEECH-008 повторного model-job нет. Поэтому причинный runtime-критерий и counterfactual **не подтверждены**, а патч остаётся экспериментальным и выключенным.

## Проверенная математика

- Приложенный независимый reference содержит **48 направленных проверок**: 2 seed × 6 длин окна × 4 параметрических группы.
- Исходные reference-тесты: **5/5 прошли**.
- Максимальная абсолютная ошибка corrected VJP относительно конечной разности: **3.31×10⁻¹¹**.
- Максимальная ошибка старого прямого переноса credit: **0.466**; медиана — **0.0428**.
- Corrected вариант имел меньшую ошибку в **36/48** строках. Это проверка производной на гладком synthetic subgraph, а не доказательство улучшения речи.
- После изолированного применения патча, до единственного job: **7/7** pure tests прошли. После ошибки, уже без model-job, исправление harness и reconciliation проверены четырьмя pure integrity tests; итоговый лёгкий набор: **11/11**, плюс `py_compile`.

## Что реально произошло в защищённом запуске

Preflight не импортировал PyTorch и прошёл при вычисленном лимите **2,389,316,403 bytes**. Защищённый launcher повторно измерил доступную память; фактически Job Object выдал округлённый лимит **2.50 GB**, пик процесса — **0.99 GB**. Лимиты: 55% физической RAM, 40% свободной RAM, 40% CPU, минимум 2,000,000,000 bytes; внутренний таймер 112 s, watchdog 120 s, один Torch thread.

Диагностический child установил `CUDA_VISIBLE_DEVICES=-1`; реальное default device было `cpu`; `torch.cuda.is_initialized()` оставался `false`. Ошибочного запрета из-за одной лишь доступности CUDA не было; `torch.cuda.is_available()` не вызывался. Проверки CPU для параметров SLL и float64 reference tensors прошли до harness-ошибки. Полный аудит tensor receivers после `learn()` не был достигнут.

Сохранённый JSONL содержит ровно две записи: старт и ошибку. В `learn()` не вошли; поэтому не измерены:

- corrected/legacy raw tick credit на настоящем `learn()`-пути;
- gradient agreement по `z`, Mesh input, `E`, `T`, `W` в реальном SLL;
- exact OFF/ON branch parity, receiver/apical inputs и tick-mask checks;
- равнобюджетный counterfactual, production-LR step comparison и изменение CE/NLL;
- held-out речь и полезная генерация.

Полный организм, checkpoint, живой Mesh-forward, обучение весов и физиология не запускались и не менялись. Входы — synthetic fixed readout frames, не биологические спайки.

## Отказ harness и сохранность evidence

1. Причина остановки model-job — незамкнутая переменная `rate_bins` в диагностическом oracle. Она вычислялась внутри nested `mesh_for()`, но затем читалась из соседней функции `actual_parameter_deltas()`. Corrected runner теперь формирует этот rate-градиент в охватывающей функции; pure AST integrity test проверяет привязку. **Corrected runner после исправления не запускался.**
2. После выхода дочернего процесса launcher получил ещё одну ошибку при печати кириллического лога в Windows CP1251 console. JSONL и Job Object log уже были сохранены. Точный runner/launcher попытки сохранён отдельно; итоговый ledger reconciled с кодом возврата из limiter и JSONL. Launcher исправлен для безопасного ASCII fallback, но повторно не запускался.
3. Job ledger фиксирует `attempt_count=1`, `retry_allowed=false`; эти файлы оставлены в evidence archive.

## Изменённые и проверенные области

- Патч: reviewed-lab `ziwago/cortex/spiking_language.py`, SHA before `ec10fd…30c4`, after `e5daf27e2fd45d6ea937573a2835faab2ed00bf11292d576c6329590666fc3ee`.
- Diff содержит только class-level выключатель и экспериментальный VJP между `W @ error` и temporal-bin reshape. `__init__`, `cortical_features`, `predict`, `step`, pooling, temporal-credit mapping, Mesh-forward, физиология, нейронное возбуждение и production-веса не менялись.
- Production copy в проекте наблюдалась с SHA, совпадающим с непатченым pinned source. Экспериментальная правка туда не переносилась.
- Harness: исправлен `rate_bins` helper и печать Unicode после единственной неудачной попытки; доработанные файлы помечены как post-attempt и не прошли защищённый runtime-прогон.

## Следующее решение

Архитектурная приёмка SPEECH-008 пока не доказана. Следующим разрешённым шагом должен быть отдельный корректирующий эксперимент/задание, которое явно разрешает новый один защищённый SLL-job после исправленного harness и hash/preflight проверки. До этого патч остаётся только в лаборатории и `OFF`. Этот отчёт не начинает SPEECH-009.
