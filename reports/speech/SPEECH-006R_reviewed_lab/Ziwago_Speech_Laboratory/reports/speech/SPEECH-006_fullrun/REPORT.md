# SPEECH-006 — объединённый запуск и отчёт

**Статус: PARTIAL.** Ресурсы позволили выполнить прогоны, но SPEECH-006 не принят полностью: причинная train/eval route-пара не была сохранена, а лимит в четыре model-job исчерпан. SPEECH-007 не запускался.

## Что установлено

- Decoder scores присутствовали, но во многих позициях не было Mesh-события: extractor отличал `PRESENT_EVENTLESS` от отсутствующего выхода. В двух seed после 48 target attempts C48 был полностью eventless на кейсе `ho_8_9_10` (0/3 content, 0/1 EOS). В teacher-forced held-out probe C0 давал одно eventful content-предсказание из трёх в обоих seed; оно было неверным (seed06 rank 4, NLL 2.8324; seed07 rank 5, NLL 2.832657). Общая C0/C48 поддержка равна нулю, поэтому разность NLL не определена.
- Успешный seed06 zero-input living recovery временно вернул события, но без устойчивого навыка: 0 ms — 0/3 events, top1 0/3, 16 ms — 2/3 events, top1 0/3, 64 ms — 0/3 events, top1 0/3, 128 ms — 2/3 events, top1 1/3. На 128 ms один из трёх content targets был top-1, EOS оставался eventless. Free-run не запускался; полезная генерация не подтверждена.
- Физические часы chemistry/cortex совпадали с горизонтом 0/16/64/128 ms; фаза оставалась awake, replay/sleep не запускались. Средняя zonal Ca была 7.09 при 0 ms, 6.82 при 16 ms, 6.98 при 64 ms, 6.87 при 128 ms; ACh рос примерно 0.611→0.655, NE снижался 1.118→0.451, ADO рос 0.0096→0.0176. Это не монотонная кривая возврата спайков. На части тиков телеметрия показывала `zonal_spike_count=0`, одновременно с ненулевым Mesh-event frame.
- Seed06 обучение: 16 волн, 48 attempts, 24 token updates, 508 зональных spikes. Seed07: 16 волн, 48 attempts, 23 updates, 512 spikes и 23 Mesh-event tokens в тренировочной телеметрии; при C48 held-out probe Mesh-события отсутствовали. Это не доказывает, что веса не учатся: в выбранном тесте доступность физического события ограничивает оценку токена.

**Проксимальный барьер речи** в tiny setup — отсутствие eventful Mesh-forward в большинстве целевых позиций после training anchor. Естественная пауза иногда возвращает события, но не восстанавливает стабильную правильную речь. Это локализует симптом; единственную причину train/eval расхождения эксперимент не доказал.

## Выполнение и ресурсы

Запущено ровно **4/4** model-job, считая SPEECH-006R seed06 и три seed07 попытки. Политика не ослаблялась: CPU-only, 1 Torch thread, лимитер 55% RAM / 40% свободной RAM / 40% CPU, минимальный cap 2.00 GB, watchdog 120 s. Все свежие preflight прошли: process cap был 3.513 GB для seed06 и 3.692–3.708 GB для seed07. Пиковое использование каждого job было около 1.10 GB; времена 32.47 s, 20.30 s, 18.34 s и 17.60 s. Ни одна попытка не упёрлась в RAM или watchdog.

Seed06 job завершился успешно. Три seed07 jobs завершились с кодом 1 после выполнения обучения и C0/C48 probes, каждый из-за исправляемой ошибки diagnostic harness: (1) несовместимое имя `records`; (2) no-reward контрфактуал вернул `None` вместо числового RPE; (3) route artifact включил Tensor `syntax_context` в JSON. Это ошибки инструмента фиксации, не ошибки модели. Последняя попытка дошла до записи route результата, но JSONL остался пустым и сравнение нельзя использовать как evidence. Tensor-safe compaction добавлен после лимита и прошёл pure/mock проверки; live route path не перезапускался.

## Train/eval причина и ограничения

`first_divergence.json` помечен **NOT_MEASURED**. В коде остаются статические кандидаты: `training_active=True` в `flat.py:3493`, `training_reward()` до `_prepare_language_query()` (`flat.py:3720` и `:3743`), эффект reward в `integrated.py:1714–1719`, и изменение learning gates внутри evaluation context (`flat.py:1604`). Ни один из них не объявляется причиной без сохранённого matched-state сравнения. `training_active`, pre-query reward, `cortical_learning`, dwell и `plastic_override` не получили пригодной для отчёта причинной пары.

Учительские C0/C48 probes восстановили runtime/selected weights/RNG/physiology; seed06 recovery probes также откатывали снимки точно. RNG rollback покрывает лишь S004 Python/NumPy/global Torch/temporal-generator subset. Durable-state inventory частичный (выбранные tensor groups и language-memory ledger), поэтому инвариант всех learned weights всей системы не доказан. `C24` подробный manifest, full alias inventory, free-run max-4 и recovery seed07 не получены.

Измерения относятся к крошечному синтетическому fixture, CPU и `c_m=0.1`; перенос на полный организм и реальную полезную речь не следует из этих результатов. Checkpoint не загружался и не сохранялся; production source, физиология, правила обучения и веса не изменялись.

## Следующее решение

Не менять физиологию и не увеличивать эпохи по этим данным. Следующий измерительный шаг после отдельного решения архитектора — новый ограниченный matched-state route capture с incremental JSON-safe streaming: сначала exact replay, затем одиночные факторы `training_active` и pre-query reward. Текущий лимит SPEECH-006 исчерпан; SPEECH-007 не запускается автоматически.

## Evidence

`launch_ledger.jsonl`, `resources.log`, `rest_curve.jsonl`, `route_controls.jsonl`, `first_divergence.json`, `target_rows.jsonl`, `rollback_checks.json`, raw JSONL/logs, hashes, spec, reviewed harness и pure tests. Checkpoint и полный снимок runtime не включены.
