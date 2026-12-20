# Воспроизведение в рабочем Ziwago18

Архив содержит профиль, изменённые модули, тесты и журналы. Он предназначен для этой рабочей версии Ziwago18. Остальные модули проекта, окружение, GPT-2 assets и Main8 остаются на месте. Полный старый checkpoint в комплект не входит. Не заменяйте файлы в другой версии проекта без сравнения исходников.

## Задать вопрос

В корне проекта выполните

```powershell
.\tools\ask_voice.ps1 -Prompt 'Что производят пчёлы?', 'В какой стране находится Токио?'
```

[Сценарий](../../../tools/ask_voice.ps1) использует [bilingual.pt](bilingual.pt), CPU и Windows Job Object. Для каждой команды создаётся локальный журнал с текстами вопросов. Запросы по умолчанию независимы. При `-Continuous` состояние внутри серии сохраняется. Все модели этого опыта обучены на малом наборе, могут уверенно отвечать про другой объект и не подходят для справочных запросов.

## Построить отдельную копию

У следующих команд новые имена файлов. При повторении выбирайте ещё один каталог. Для одной сети нужен один процесс. Оригинальные журналы содержат измеренные индивидуальные лимиты RAM 12% либо 13% и CPU 30%. На основной проверке памяти использовано до 1.87 ГБ по Job Object. Выбор доступной памяти проверяется при каждом запуске лимитером.

```powershell
$py = (Resolve-Path .\reports\speech\.venvs\speech013r_py314\Scripts\python.exe).Path
$out = New-Item -ItemType Directory -Path (Join-Path 'reports/speech' ('voice_copy_' + [guid]::NewGuid().ToString('N')))
function Invoke-ZiwagoVoiceExperiment([string]$Name, [string[]]$VoiceArguments) {
    & $py -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/$Name.log" -- $py -I -B tools/mesh_voice.py @VoiceArguments
    if ($LASTEXITCODE -ne 0) { throw "See $out/$Name.log" }
}
Invoke-ZiwagoVoiceExperiment 'base' @('fit',"$out/base.pt")
Invoke-ZiwagoVoiceExperiment 'free' @('score',"$out/base.pt")
Invoke-ZiwagoVoiceExperiment 'plus' @('fit',"$out/plus.pt",'--base',"$out/base.pt",'--data','tools/voice_add.json')
Invoke-ZiwagoVoiceExperiment 'transfer' @('score',"$out/plus.pt",'--data','reports/speech/voice_recovery/transfer.json')
Invoke-ZiwagoVoiceExperiment 'continuous' @('score',"$out/plus.pt",'--continuous')
Invoke-ZiwagoVoiceExperiment 'ru' @('fit',"$out/ru.pt",'--base',"$out/plus.pt",'--data','tools/voice_ru_train.json')
Invoke-ZiwagoVoiceExperiment 'ru_score' @('score',"$out/ru.pt",'--data','tools/voice_ru_eval.json','--max-tokens','32')
```

В качестве новых данных для `fit --base` используйте JSON-массив пар вопроса и ответа в UTF-8 по образцу [voice_add.json](../../../tools/voice_add.json). Добавление факта не означает удаление противоречащего ему старого ответа. Для расширения требуются сохранённые статистики. [span.pt](span.pt) — ранний файл только для вывода. [base.pt](base.pt) содержит ту же матрицу W с дополнительными статистиками. Оценочные файлы никогда не передаются в fit.

Для прогонов контроля передайте `score` вариант `--control adaptive`, `--control no-memory`, `--control last-window`, `--control uncentered` или `--control permute-W`. Последние два в отчёте ограничены `--max-tokens 1`. Для второй инициализации передайте `fit` аргумент `--seed 43`. Для проверки непрерывной калибровки используйте `fit --base` с моделью plus, [rehearsal.json](rehearsal.json) и `--continuous`. Для паузы — `score` на plus с [early.json](early.json), `--continuous --rest-ticks 60`.

## Проверить причинные данные и код

Лёгкий пересчёт существующих записей выполняется без загрузки модели. Модельные пробы ниже используют по одному защищённому процессу. Для pytest применён системный Python с установленным pytest. Не запускайте его вместе с моделью.

```powershell
& $py -I -B reports/speech/voice_recovery/audit.py
& $py -I -B reports/speech/voice_recovery/address_probe.py
& $py -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/probe.log" -- $py -I -B tools/probe_voice_state.py "$out/plus.pt"
& $py -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/rollout.log" -- $py -I -B tools/probe_voice_state.py "$out/plus.pt" --rollout
python -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/tests.log" -- python -B -m pytest -q -p no:cacheprovider tests/test_centered_branch_credit.py tests/test_language_event_alignment.py tests/test_local_projector.py tests/test_mesh_recovery_dwell.py tests/test_dwell_refractory_continuation.py tests/test_v22_learning_sdr_dendrite.py tests/test_v19_spiking_language.py::V19Tests::test_teacher_likelihood_measures_tokens_without_runtime_mutation
```

Итог в [regression.log](regression.log). Воспроизведение архивного ответа требует установленного рядом Main8 с совпадающими SHA-256 исходных данных. Только в этой проверке используется исторический путь.

```powershell
& $py -B tools/limited_run.py --ram-pct 13 --cpu-pct 30 --log "$out/main8.log" -- $py -I -B tools/main8_recall.py --archive-beam --prompt "Can running outdoors clear the mind before writing an essay without grammar errors?" --prompt "What is the capital of France?" --report "$out/main8.json"
```
