# SPEECH-006R — evidence report

**Статус: `BLOCKED_RESOURCE`**. Resource gate завершён до импорта PyTorch. Максимальный child-process cap по неизменным настройкам 55% total / 40% available / 40% CPU составил 1,511,158,579 байт (1.511 GB decimal), ниже обязательных 2,000,000,000 байт. Единственный разрешённый model-job не запускался; повторных попыток не было. Поэтому естественное восстановление, C0→C48, оценка событий, обучение и rollback — `NOT_RUN`, причинного вывода о физиологическом восстановлении нет.

## Ресурсный шлюз

`Get-CimInstance Win32_OperatingSystem` был запрещён средой; использованы лёгкие read-only показатели `.NET ComputerInfo` и `Get-Counter`. Для расчёта взяты согласованные total=17,111,343,104 и available=3,777,896,448 bytes. По формуле limiter `min(floor(total*0.55), floor(available*0.40))` cap равен 1,511,158,579 bytes. Лимиты не менялись, процессы не завершались. PyTorch не импортировался; модель и checkpoint не загружались.

## Сделано

- Подготовлен portable `Ziwago Speech Laboratory` bundle: 144 актуальных Python-файла полного `ziwago/` дерева, 15 файлов import-closure/исследовательского harness, минимальные конфиги, synthetic fixture, manifests и команды. В ZIP 177 файлов, CRC и privacy scan прошли; SHA-256 приведён в `bundle_integrity.json`.
- Включены только синтетические данные SPEECH-002 и компактный синтетический S004 результат, необходимый для S005 import path. Checkpoints, tensor dumps, `.git`, secrets, personal data, virtualenv/cache и сторонние corpora отсутствуют.
- Две EWT-derived BA44 таблицы заменены schema-compatible пустыми synthetic placeholders. Исходные SHA-256 и hash исходного корпуса зафиксированы в `portable_bundle/Ziwago_Speech_Laboratory/asset_manifest.json`. Поэтому bundle — не exact-parity пакет; runner блокирует этот вариант по умолчанию и допускает его только с явным `--allow-synthetic-assets`.
- В копиях `ziwago/v2_spec/data.py` и `ziwago/v1_spec/assets/config_v1.0.yaml` workstation paths заменены относительными `data/...`; исходные и bundled SHA-256 записаны в source manifest. Production-файлы не менялись.
- Диагностический helper исправляет валидацию конечного неотрицательного tolerance, обязательных/уникальных target identifiers, невалидных score statuses и раздельных eventful/scored denominators. Дифф приложен.
- 10 pure tests прошли; диагностический helper, tests, recovery harness и builder прошли `py_compile` без исполнения модельного кода.

## Не выполнено

| Пункт | Результат |
|---|---|
| C0→C48 на seed 20261206 | `NOT_RUN_RESOURCE_GATE` |
| C0/C48 held-out probes и common scored support | `NOT_RUN_RESOURCE_GATE` |
| Непрерывное восстановление 0/16/64/128 ms | `NOT_RUN_RESOURCE_GATE` |
| Метрики physiology/spikes/Mesh и natural recovery | `NOT_RUN_RESOURCE_GATE` |
| Проверки rollback в model runtime | `NOT_RUN_RESOURCE_GATE` |
| SPEECH-007 | Не начинался по прямому указанию |

Критерии причинного вывода об организме не оценивались. Portable runner — подготовленный код, не выполненный эксперимент; его PyTorch/runtime-путь не валидировался на этой машине. В нём сохранён явный fail-closed asset gate.

## Результаты лёгких проверок

`pure_tests.log`: 10/10 passed. `py_compile.log`: exit code 0. Ни один запуск не импортировал PyTorch. `diagnostic_contract.diff`, `dataset_manifest.json`, `source_hashes.json`, `rollback_checks.json`, `recovery_curve.jsonl`, `target_rows.jsonl`, `launch_ledger.jsonl`, `resources.log` и bundle integrity/hash включены рядом.

## Воспроизведение

Портативная лаборатория поставлена отдельным ZIP. Сначала изучить её README и pinned asset hashes. Модельный job выполнять можно только в другой среде, после собственного read-only resource gate, при неизменных параметрах задания и явном решении архитектора о синтетических placeholder assets. Этот пакет не является разрешением на SPEECH-007.
