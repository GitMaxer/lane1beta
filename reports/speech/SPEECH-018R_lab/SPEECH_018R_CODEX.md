# SPEECH-018R — завершение G3.11, Compositional Prediction / Interference Capacity Audit

## Решение архитектора

SPEECH-018 закрыт как BLOCKED_HARNESS_BEFORE_FIRST_FORWARD / NO_SCIENTIFIC_DATA. Два фактических protected model invocations вместо одного разрешённого — нарушение протокола, даже если первый завершился до Torch. Оба старых ledger и все исходники сохранить неизменными в старой лаборатории. Не переносить результаты, output или старый ledger в новую лабораторию. Новый слот разрешён ровно один, исключительно для SPEECH-018R; никакого SPEECH-019.

## Неизменные условия

Авторитетный научный протокол — оригинальный `SPEECH_018_CODEX.md` и `runtime_plan018.json` (SHA-256 `53a94de0137631a75df56237c91c1982a28e3edc1a5770ffc3ed684de58cc018`). Два seed 20262900, 20262901; 4 токена; 64 train, 64 heldout, 64 reserved; 16 парных шагов x 8; L2 .008, path .128; Frozen / Native / Exact CE; alpha .15, rho .70. Та же геометрия, matched isolation, reset, реальный native credit, exact reference, W0 заморожен, Wrefit только диагностический, те же критерии качества. Не менять dataset, seed, budget, learning objective, правила допуска/отбора по результату, production. Не менять точный исходный `S018_MANIFEST.json`. Дополнительный `S018R_MANIFEST.json` охватывает всю исправленную лабораторию. Исходники production pinned, checkpoint не загружать, полный организм не создавать, VJP OFF. Native credit не заменять эталоном и не делить дополнительно на четыре.

## Что исправлено

- Сохранено исправление Codex: `params_zero={E,T,W_zero}` для калибровки и единственная загрузка inherited runtime. Dry path и model path теперь вызывают общую `prepare_pre_torch`; второй вызов цепочки в том же процессе запрещён по смыслу контракта, не использовать его. Проверяется точный origin/SHA S016R projection (`dde04832af9bc06987f90535a258e8a5f7ea07f50a64d5501b28cf889e8b42f7`).
- Checkpoint step 0 определяет support; все обученные checkpoint forward/reset получают `Z` своей ветви, не исходную Z. Логируются хеши Z, действительная последовательность (включая one-tick reset), decoder ID и фактическое количество decoder frames. Изоляция зон не оценивается как 4-классовая задача. Дополнены физические записи для геометрии. Native captures добавлены в общую replay audit и сохраняют h/sequence/Z hash. Перед коммитом обеих ветвей проверяются замороженные параметры, топология, бюджет и расписание, устранён доступ к tuple через строковый ключ. Для реального обновления используется pinned S016R `_project_z_candidate`, как требовал исходный протокол; float64 projection прежней mock-ветви не используется в реальном learning path. FD: сохранён прежний float32 diagnostic 1e-3, добавлен независимый float64 oracle 1e-7 и mixed parity analytic actual/oracle; только стабильная ветвь. Не менять gate задним числом.
- `rescore_speech018.py` теперь различает calibration, reset, repeat, perturbation, isolation, minibatch и полные checkpoints; проверяет план, IDs, native captures, фактические сохранённые NPZ, путь и frozen E/T/W/R, хеш evaluated Z, обычную NLL, per-bit accuracy, transitions, reset и reserve retention. Он не выводит научный PASS из exit code. Исходный S018 terminal сохранён в старом evidence, не исправляется задним числом.
- Глобальный one-shot marker `reports/speech/.model_slots/SPEECH-018R.json` создаётся с exclusive create перед model Popen, независимо от output; protected child создаёт `.child_started.json` также exclusive. Разрешён только канонический `SPEECH-018R_lab/output`. Не удалять marker, не перемещать output или ledger, не запускать bootstrap --model-job вручную. Даже ошибка до Torch расходует слот. При наличии marker остановиться. Dry-validation не создаёт marker; preflight/resource failure до marker не расходует слот. В evidence копии обоих marker.

## Проверки архитектора и границы

27/27 локальных pure/mock tests в Linux `-I -B`, NumPy 2.3.5; 18 исходных, 5 Codex runner, 4 новых. В новом тесте выполняется actual runner `_prepare_seed`, `_learn_seed_step`, `_finalize_seed` на двух seed с mock native backend и извлечённой из pinned исходников тестовой projection; 64 принятых mock batch, 264 reconstructed mock credit, 64 проверенных NPZ snapshot, проверка wrong Z/decoder tick/denominator. Отдельно actual `_initial_state` и `_baseline_and_controls` выполняются через FourClassBackend и make_forward4 с подменённым tensor/runtime API, не через отдельный калибровочный stub. Это проверки управляющего кода, не научные результаты. `projection_test_snapshot.py` только для тестов, не для production/model job. 113 inherited tests на Windows должны быть повторно запущены; не заявлять 140/140 до фактического запуска. Живой Torch, Windows Job Object, реальные Windows import origins в этой итерации архитектором не проверены. Если любой gate не проходит, остановиться, сохранить traceback и не занимать слот. Не исправлять runner после расходования слота с целью повторного запуска.

## Команды на Windows

Распаковать корневой каталог `SPEECH-018R_lab` в `reports/speech/`, строго новый каталог. Сохранить существующие проверенные S017/S016R/S015R зависимости в их исходных каталогах и venv SPEECH-013R. Запускать из корня Ziwago18 (PowerShell):

```powershell
$root = (Get-Location).Path
$py = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
$lab = Join-Path $root 'reports/speech/SPEECH-018R_lab'
& $py -I -B (Join-Path $lab 'launch_speech018.py') --project-root $root --preflight-only
```

Проверить `status=PASS`, 140 тестов (113 inherited + 27 current), полный mock, protected command validation PASS, model_started=false, torch_imported=false, минимум cap 2e9. RAM 55% total / 40% available, CPU 40%, single-thread CPU, CUDA hidden, internal deadline 100 s, watchdog 120 s. Не ослаблять ограничения. Перед запуском убедиться, что ни одного marker и model ledger S018R нет. Только затем:

```powershell
& $py -I -B (Join-Path $lab 'launch_speech018.py') --project-root $root --run-model
```

Один model-job. После выполнения, если есть raw JSONL:

```powershell
& $py -I -B (Join-Path $lab 'rescore_speech018.py') --project-root $root --raw-jsonl (Join-Path $lab 'output/model_job_01/cases.jsonl') --output (Join-Path $lab 'output/independent_rescore.json')
```

Отчёт на основе фактов: раздельно launch status, scientific data completeness, quality, acquisition, reserve retention, per-bit metrics, isolation ratios и refit. Если отсутствие данных — явно NOT_RUN. Сохранить все логи/ledger, raw JSONL, NPZ, source snapshots, rescore и report. Запустить `build_evidence018.py` из новой лаборатории для `SPEECH-018R_evidence.zip` (не включать venv/checkpoint). Не удалять исторические артефакты. SPEECH-019 самостоятельно не начинать.
