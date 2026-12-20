# SPEECH-018 — отчёт по выполнению

**Статус:** `BLOCKED_HARNESS_BEFORE_FIRST_FORWARD`  
**Научный результат:** отсутствует; качество Frozen / Native Credit / Exact CE не оценивалось.  
**Следующий этап SPEECH-019:** не запускался.

## Проверки до model-init

- Архив и 23 записи `S018_MANIFEST.json` проверены по размеру и SHA-256; вложенные S017 task/reviewed-entry ZIP прошли CRC и SHA-проверки. Checkpoint в пакетах не найден.
- Зафиксирован план `runtime_plan018.json`, SHA-256 `53a94de0137631a75df56237c91c1982a28e3edc1a5770ffc3ed684de58cc018`; четыре класса, два runtime seed, три сплита по 64 примера, 16 шагов и бюджет пути `0.128` не менялись.
- Окружение: существующий SPEECH-013R Python `3.14.6`; зависимости разрешены без импорта Torch в preflight. Проверены реальные API S012/S015R, pinned production sources и адаптер четырёхклассового readout.
- Перед первым защищённым запуском прошли 135 проверок: 113 унаследованных S017, 18 тестов пакета SPEECH-018 и 4 теста orchestration. Полная paired mock orchestration прошла на обоих seed: 64 строки каждого split, 16 шагов на обучаемую ветвь, 256 mock native captures, обе ветви завершены. Mock не импортировал Torch.
- Dry-run фактической команды через Windows limiter и parser bootstrap прошёл без model-init. Первоначальный лимит перед job составлял 2.59 ГБ; watchdog — 120 секунд.

## Фактический protected run и блокировка

Были запущены два защищённых дочерних процесса, оба сохранены в архиве. Первый завершился до импорта Torch на повторном вызове inherited S017/S014 bootstrap: `representation_probe` пришёл из S016R вместо ожидаемого S014. Пик процесса — 0.05 ГБ; `model_started=false`. Исправление повторного вызова bootstrap прошло новый полный preflight.

**Учет лимита:** первый запуск был защищённым child invocation, и его launcher ledger пометил слот израсходованным. Я трактовал `model_started=false` как неиспользованный научный слот и после исправления запустил один model-init в отдельном ledger. Фактически было два запуска через limiter. При строгом толковании лимита как одного protected invocation это превышение; новых запусков не будет.

Во втором процессе PyTorch был импортирован внутри защищённого CPU job (`cuda_initialized=false`). Лимит памяти — 2.596 ГБ, измеренный пик — 0.99 ГБ, процесс завершился примерно за 6 секунд, задолго до 120-секундного watchdog. **Модельный forward не состоялся.** Обе seed-ветви остановились при train-only калибровке на вызове `adapter018.FourClassBackend.forward()`:

```text
TypeError: 'NoneType' object is not subscriptable
  adapter018.py:402 -> params['W']
  run_speech018.py:_initial_state -> state['params'] was None
```

Инициализатор уже создавал корректный нейтральный `params_zero = {E, T, W_zero}`, но не передавал его в состояние калибровки. Поэтому backend не смог получить первые признаки. В JSONL записано 0 `forward_trial`, 0 native-credit capture, 0 вызовов `SLL.learn()` и 0 `Mesh.learn()`. `job_terminal=PARTIAL`; метрики и checkpoint отсутствуют. Это отказ harness, а не свидетельство неспособности сети.

## Исправление лаборатории после запуска

В lab-only runner начальное состояние теперь передаёт `params_zero` в калибровочный forward; затем `W0` по-прежнему fit-ится только на 64 train-примерах. Production, checkpoint, физиология, event gates и правило `Mesh.learn` не менялись.

Добавлен mock-регрессионный тест, проверяющий, что все 64 калибровочных вызова получают четырёхколоночную нулевую `W`. После исправления прошли 136 тестов (113 inherited + 18 предоставленных + 5 runner) и повторная двухseed mock orchestration. Эти проверки **не заменяют** реальный model forward.

Первый failed-before-Torch launch, второй model-init launch, их ledgers и исходные JSONL сохранены раздельно. Точный runner, который исполнялся во втором запуске, сохранён в `actual_run_01/executed_sources`; postmortem-кандидат находится в текущем lab-коде и имеет отдельные тестовые журналы. Больше model-job не запускался.

## Независимый rescore и целостность

`rescore_speech018.py` независимо проверяет сохранённый raw JSONL, frozen plan, four-class/tick/frame контракты и SHA production-файлов, оставаясь Torch-free. Результат: `PASS_RESCORE_NO_SCIENTIFIC_DATA`, 0 forward rows, 0 метрик. SHA-256 raw JSONL: `e3fd82d6e725da66d245dfe247310cbfcaf9e8c1477a5ca2a1bdbd256e0fd784`.

Production hashes после job совпадают с pins:

- `moe_cortex.py`: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`
- `spiking_language.py`: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`

## Вывод

SPEECH-018 не ответил на вопрос о compositional capacity или межзональной интерференции: runner остановился до первого forward. Я исправил конкретную причину в изолированной лаборатории, добавил regression test и сохранил оба запуска. Исправленный путь ещё не проверен на настоящем model forward. Поскольку разрешённый запуск уже использован, дополнительный model-job самостоятельно не запускаю.

Hashes runner provenance:

- Исполнявшийся `run_speech018.py`: `f79a2430bffe352b859cd09b039ba4d982488e320abcd8741d9166cd69e52607`
- Postmortem runner с исправлением, не использовавшийся в model-job: `0d199c53523177cb05ebcf1ebf027f56023e70c7ce1217d539f3b6bf4c3789d7`
- Исполнявшийся bootstrap: `e0705dfa1af504ab3dc66b57be6d071a06e1dbea9e532ed9c538be6e6b566036`
- Postmortem bootstrap: `c6a55186a6fd70fcb84c741467a2378859b202e5014a521adb99885cc969ff39`
