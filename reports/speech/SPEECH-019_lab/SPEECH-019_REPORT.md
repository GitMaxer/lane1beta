# SPEECH-019 — G3.12 Zonal Fusion / Forward Capacity Audit

## Итог

**Статус: `RUNTIME_BLOCKED_BEFORE_FIRST_FORWARD` / `MODEL_SLOT_CONSUMED_NO_RETRY`.**

Научный прогон не состоялся. Единственный разрешённый защищённый model-job был вызван и остановился на повторной проверке происхождения модулей до импорта Torch и до первого forward. По правилу этапа слот израсходован; повторный model invocation не выполнялся и запрещён.

Исходные принятые результаты SPEECH-018R, в том числе второй seed и finite-difference gate, не переоценивались. Production, checkpoint, физиология, event gates, alpha и действующие правила пластичности не менялись.

## До model-job

- Архив SPEECH-019 и 26 файлов пакета прошли CRC/SHA-проверки; пакет не содержал checkpoint.
- Проверен фиксированный план `runtime_plan019.json` (`SHA-256: 378c4777fb1e6ea73d6e1b22ea75a8193e0b5672a42f7afc35e782e07aeaef5e`) и унаследованный split plan SPEECH-018 (`SHA-256: 53a94de0137631a75df56237c91c1982a28e3edc1a5770ffc3ed684de58cc018`).
- Все **150 тестов** прошли: 140 унаследованных и 10 новых; Torch не импортировался.
- Полная mock orchestration двух seed прошла: **2400 forward-записей**, независимый mock rescore — `PASS_FORWARD_RESCORE`, 2400 уникальных replay ID, `learning_calls=0`.
- Фактическая защищённая команда проверена через Windows Job Object limiter. Контрольный вызов завершился с `model_started=false`, `torch_imported=false`; model marker при этом отсутствовал.
- Ресурсный шлюз прошёл: перед проверками лимит памяти был **2.09 ГБ**, после проверок **2.20 ГБ** при минимуме **2.00 ГБ**; CPU cap — 40%. При model-job limiter рассчитал **2.23 ГБ**.

Полный журнал preflight: `output/preflight_latest.json`. Отдельные логи импорта, тестов, mock, rescore и проверки команды сохранены в `output/`.

## Причина остановки

В `bootstrap_speech019.py` функция `_model_job()` сначала вызывает `pre_torch_contract(root)`, затем — `s018.prepare_model_runtime(root)`. Первый вызов проходит унаследованную цепочку импорта SPEECH-018R и оставляет одноимённый `representation_probe` из SPEECH-016R в `sys.modules`. `prepare_model_runtime()` внутри вызывает `prepare_pre_torch()` и повторяет цепочку. SPEECH-014 проверяет точный origin в `bootstrap_speech014.py`; повторная проверка получает кэшированный путь SPEECH-016R и падает с:

```text
RuntimeError: import origin mismatch for representation_probe:
...\reports\speech\SPEECH-016R_lab\representation_probe.py
```

Ошибка появилась до `import torch` и до запуска `runtime019.run_seed()`. Следовательно, это дефект жизненного цикла модулей в bootstrap, а не результат проверки fusion или модели.

Минимальное исправление для будущего запуска — не вызывать `pre_torch_contract()` перед `s018.prepare_model_runtime()`: последний сам выполняет проверенную pre-Torch цепочку и возвращает её контракт как `ctx["preflight_contract"]`. Перед ним можно оставить только локальные проверки manifest/плана и SHA production-файлов, которые не импортируют унаследованные helper-модули. В этом этапе исправление не запускалось: одноразовый слот уже потреблён.

## Данные model-job

- Слот: `attempt_count=1`, `retry_allowed=false`.
- `forward_count=0`; seed и ветви не стартовали.
- `torch_imported=false`, `checkpoint_loaded=false`.
- `SLL.learn` и `Mesh.learn`: 0 вызовов.
- Сырые JSONL: `output/model_job_01/cases.jsonl`, SHA-256 `0862b6ebd9feb6fdd420603fe9eaf5fc334588dbcc7abd1d52e372531d21eeeb`.
- Независимый rescore сохранён в `output/independent_rescore.json`; он корректно вернул `BLOCKED_RESCORE: incomplete seed`, потому что ни одна seed-ветвь не завершилась. Mock rescore остаётся отдельным успешным контрольным результатом.
- Ledger и limiter/launcher logs сохранены в `output/model_job_01/` и `output/launch_ledger.json`.

Production SHA-256 после запуска совпали с закреплёнными значениями:

- `ziwago/cortex/moe_cortex.py`: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`.
- `ziwago/cortex/spiking_language.py`: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.

Маркеры SPEECH-018R сохранены и проверены на неизменность. Созданы маркеры SPEECH-019 reservation/child claim; их наличие фиксирует запрет повтора.

## Научный вывод

Сравнения Max, L2 Fusion и Mass-matched Max на настоящем NeuroMesh/SLL нет. Геометрия зонального объединения, readout-метрики, качество и поведение второго runtime seed **не измерены**. Mock подтверждает только согласованность runner и независимого расчёта на заглушке; он не является свидетельством полезности fusion на настоящем runtime.

Для продолжения необходима отдельная новая авторизация/итерация после исправления bootstrap. В рамках SPEECH-019 повтор запрещён; SPEECH-020 не начат.
