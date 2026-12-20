# Воспроизведение и пределы проверки

Рабочий каталог Ziwago18, дата 13 декабря 2026 года. Архив содержит изменённые исходники и материалы опыта, для запуска нужны остальной проект, проектный токенизатор и существующая среда SPEECH-013R. Запускать в PowerShell последовательно. Журналы исходного опыта сохраняются в этой папке. Следующие команды создают отдельные выходы.

```powershell
$py = (Resolve-Path .\reports\speech\.venvs\speech013r_py314\Scripts\python.exe).Path
& $py -I -B -c "import psutil; print(psutil.virtual_memory())"
$d = "reports/speech/voice_memory_reliability"
$base = "reports/speech/voice_state_alignment/dialogue42.pt"
$out = "$d/repro_" + [guid]::NewGuid().ToString("N")
New-Item -ItemType Directory -Path $out | Out-Null
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
function Invoke-VoiceExperiment([string]$name, [string[]]$command) {
    & $py -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/$name.log" -- $py -I -B @command
    if ($LASTEXITCODE -ne 0) { throw "See $out/$name.log" }
}
Invoke-VoiceExperiment baseline @("tools/mesh_voice.py","score",$base,"--data","$d/score.json","--continuous","--max-tokens","32")
Invoke-VoiceExperiment calibrate @("tools/voice_contrast.py",$base,"$d/lessons.json","$out/contrast42.pt")
Invoke-VoiceExperiment calibrate_context @("tools/voice_contrast.py",$base,"$d/lessons.json","$out/context42.pt","--bind-context")
foreach ($arm in "contrast","ablated","context","context_off") {
    $profile = if ($arm -in "contrast","ablated") { "contrast42" } else { "context42" }
    $control = if ($arm -in "ablated","context_off") { "no-contrast" } else { "native" }
    Invoke-VoiceExperiment $arm @("tools/mesh_voice.py","score","$out/$profile.pt","--data","$d/score.json","--continuous","--max-tokens","32","--control",$control)
}
& $py -I -B tools/score_voice_support.py --cases "$d/cases.json" --runs "baseline=$out/baseline.log" "ablated=$out/ablated.log" "contrast=$out/contrast.log" "context_off=$out/context_off.log" "context=$out/context.log" --output "$out/paired.json"
Invoke-VoiceExperiment teach_mislesson42 @("tools/voice_revision.py","$out/context42.pt","$d/mislesson.json","$out/mislesson42.pt")
Invoke-VoiceExperiment teach_clean42 @("tools/voice_revision.py","$out/context42.pt","$d/correction.json","$out/clean42.pt")
foreach ($arm in "corrected","append") {
    $a = @("tools/voice_revision.py","$out/mislesson42.pt","$d/correction.json","$out/${arm}42.pt","--replace","$out/mislesson42.receipt.pt")
    if ($arm -eq "append") { $a += "--append-control" }
    Invoke-VoiceExperiment "teach_${arm}42" $a
}
foreach ($arm in "corrected","append","mislesson") {
    $questions = if ($arm -eq "corrected") { "revision_score" } else { "revision_short" }
    Invoke-VoiceExperiment $arm @("tools/mesh_voice.py","score","$out/${arm}42.pt","--data","$d/$questions.json","--continuous","--max-tokens","32")
}
Invoke-VoiceExperiment audit @("tools/audit_voice_revision.py",$out)
Invoke-VoiceExperiment rest4 @("tools/mesh_voice.py","score","$out/corrected42.pt","--data","$d/revision_score.json","--continuous","--max-tokens","32","--rest-ticks","4")
Invoke-VoiceExperiment transfer @("tools/mesh_voice.py","score","$out/corrected42.pt","--data","$d/transfer_score.json","--continuous","--max-tokens","32")
Invoke-VoiceExperiment transfer_off @("tools/mesh_voice.py","score","$out/corrected42.pt","--data","$d/transfer_score.json","--continuous","--max-tokens","32","--control","no-contrast")
& $py -I -B tools/score_voice_support.py --cases "$d/revision_cases.json" --runs "corrected=$out/corrected.log" "rest4=$out/rest4.log" --output "$out/rest_comparison.json"
& $py -I -B tools/score_voice_support.py --cases "$d/transfer_cases.json" --runs "transfer_off=$out/transfer_off.log" "transfer=$out/transfer.log" --output "$out/transfer_summary.json"
Invoke-VoiceExperiment latches @("tools/probe_voice_gap.py","$out/context42.pt","$d/gap_cases.json","--track-latches")
& $py -I -B tools/audit_voice_gap.py $out --track-latches
python -B tools/limited_run.py --ram-pct 12 --cpu-pct 30 --log "$out/regressions.log" -- python -B -m pytest -q -p no:cacheprovider tests/test_voice_contrast.py tests/test_voice_downdate.py tests/test_voice_revision.py tests/test_coincidence_sll.py tests/test_voice_speech_trace.py tests/test_voice_teaching_order.py tests/test_language_event_alignment.py tests/test_local_projector.py tests/test_mesh_recovery_dwell.py tests/test_voice_event_clock.py tests/test_voice_profile_integrity.py tests/test_dwell_refractory_continuation.py tests/test_voice_sdr.py tests/test_v7_query_preparation.py
```

Обычная демонстрация через ask_voice.ps1 использует исходный лимит скрипта 13% RAM и 30% CPU. Эксперименты через ограничитель использовали 12% и 30%, максимум 2,05 ГБ в этих условиях. Фактические лимиты и пики находятся в первой и последней строках каждого журнала. Матрицы модели вычислялись на CPU. Полный организм и старые большие чекпоинты не загружались. [Регрессия](regressions_final.log) охватывает 118 тестов и 19 подслучаев. Исторический полный набор не запускался. В [первом прогоне](regressions.log) ошибочный тест вычитал одно наблюдение из двух и ожидал ноль. Исправлен сам пример. Изначально наблюдатель пула устанавливался уже после привязки read-only методов экземпляра в evaluation_context. В [первой](gap.log) и [второй](gap_clock.log) попытках измерение прервалось. В дальнейшем наблюдатель устанавливается до входа в транзакцию и сверяет физические тики. Старый [диагностический журнал](gap_observed.log) пригоден для проверки токенов, но поле above там получено после метаболического торможения. Для причинных выводов используется [компаратор](comparator.log).

## Контракт

- [ContrastMemory](../../../ziwago/cognition/language/contrast_memory.py) вычисляет множества адресов слов после casefold и NFC. Для строки i сохраняет объединение разностей известных и ошибочных входов Dᵢ и направление cᵢ нормированной суммы единичных сенсорных представлений контрпримеров. Значение m равно доле Dᵢ, отсутствующей в вопросе. При m=0 возвращается тот же полюс pᵢ. Иначе передаётся единичное направление (1−m)pᵢ + m cᵢ. Это доля отсутствующих признаков, без вероятностной калибровки.
- Дополнительная привязка контекста запоминает пересечение общих слов учебных пар. Для необученной строки при полном совпадении единственного такого контекста и отсутствии известных отличительных слов передаётся нормированная средняя активность контрпримеров семейства. Иначе остаётся исходный запрос. Новая строка с совпадающим контекстом наследует след ошибок семьи и число исходных контрпримеров. Для Берлина это два родительских примера. Собственные различительные признаки берутся из нового запроса.
- [Flat](../../../ziwago/organism/flat.py) применяет след только в нативном маршруте одного полюса до подготовки коры. Идентификатор сырого выбора CA3 и его резонанс сохраняются. Все шаги ответов проходят через штатный физиологический контур и единственную W. Исключено копирование ответов из диалога. Сигнал не участвует в выборе EOS, не задаёт слова, не выключает кандидатов и не переписывает результат. В специальном профиле он может полностью заменить исходное направление, поэтому сохраняется риск потери конкретного имени. Ложное совпадение контекста и полисемия не исключены.
- [Обучение](../../../tools/voice_contrast.py) видит только lessons.json, отбирает строки с измеренной поддержкой контраста. Обновляет W на фактических событиях. Не меняет исходный банк CA3. В [обработчике](../../../tools/mesh_voice.py) версия mesh-voice-3 хранит проверяемые следы. Версии 1 и 2 работают без них.
- [Исправление](../../../tools/voice_revision.py) выполняется в новом профиле для одной ассоциации с отдельным файлом обучения. Ключ привязан к точному NFC-запросу. Файл *.receipt.pt содержит сгруппированные события X и их учебные ID для вычитания XᵀX, сумм признаков и счётчиков. В самом профиле для учёта действующих обновлений хранятся хеши. Декодер файл обучения не читает. Проверка целостности защищает от перепутанного или устаревшего урока, криптографической аутентификации авторства нет. При переиспользовании другой формулировки как нового урока, слиянии полюсов, пропуске события и потере последней поддержки токена обновление может потребовать отдельного решения. Старые уроки без журнала задним числом вычесть нельзя. Файлы текущих профилей не перезаписываются.
- [Пространственная проверка](../../../tools/probe_voice_gap.py) независимо воспроизводит баллы SLL и сдвигает только индексы клеток в пространственном блоке на одну позицию. Веса, пресинаптическое поле, история и скорость остаются прежними. Изменённые баллы в модель не попадают. Сравнение пауз использует вложенные evaluation_context и сверяет восстановление выборочных тензоров обеих колонок, RNG, часов и W между ветвями.
