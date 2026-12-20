# Рабочая память деталей события

## Как повторить

Команды выполняются из корня Ziwago18 в PowerShell. Нужен прежний BPE, код проекта и проверенная среда. Воспроизведение использует соседние папки voice_event_focus, voice_partner_trace, voice_selective_memory и voice_active_experience. Рабочие версии профилей не перезаписываются. Для нового опыта нужна отдельная пустая папка рядом с ними. Не запускать задания или pytest одновременно.

```powershell
$py = '.\reports\speech\.venvs\speech013r_py314\Scripts\python.exe'
$d = 'reports/speech/voice_detail_reproduction'
New-Item -ItemType Directory -Path $d -ErrorAction Stop
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
function Invoke-VoiceDetailJob([string]$logName, [string]$toolName, [string[]]$options) {
    & $py -I -B -c "import psutil,sys; m=psutil.virtual_memory(); print(m.available); sys.exit(int(m.available/m.total<0.26))"
    if ($LASTEXITCODE) { throw 'Low free memory' }
    & $py -B tools/limited_run.py --ram-pct 11 --cpu-pct 30 --log "$d/$logName.log" -- $py -I -B "tools/$toolName.py" $d @options
    if ($LASTEXITCODE) { throw $logName }
}
foreach ($n in 42,43) { Invoke-VoiceDetailJob "train$n" voice_detail_train @("$n") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "neutral$n" voice_detail_transfer @("$n","direct") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "direct$n" voice_detail_eval @("$n","direct") }
Invoke-VoiceDetailJob counterfactual audit_voice_details @("direct")
foreach ($n in 42,43) { Invoke-VoiceDetailJob "legacy$n" voice_detail_retention @("$n","direct") }
```

Команда для отдельного ответа на готовом профиле из этой поставки при том же запасе памяти

```powershell
$profile = "reports/speech/voice_detail_memory/direct43.pt"
& $py -B tools/limited_run.py --ram-pct 11 --cpu-pct 30 --log "$d/demo.log" -- $py -I -B tools/mesh_voice.py ask $profile --max-tokens 10 --continuous --prompt "Today John sent Tom a book. Who received the item? Give details." --prompt "Yesterday John sent Tom a hat. Who received the package? Give details."
```

## Измерительный контракт

* [Учебные и контрольные вопросы](../../../tools/voice_detail_data.py) используют одни имена и знакомые однотокенные слова. Каждая учебная сцена даёт две перспективы, порядок отправитель → получатель. Комбинаторный тест меняет предмет и день независимо на четырёх других связях. Отсутствие контрольных пар в учебном журнале проверяет ActiveExperience. Две инициализации и два порядка дают 128 предъявлений 32 уникальных вопросов. Повторы зависимы.
* Вектор запроса для коры остаётся прежним. Дополнительная сенсорная ветвь читает уже выровненные числовые представления BPE. По восьми калибровочным входам с постоянным вопросом об объекте измеряются два независимых изменения в сцене. Выученный запрос подробностей представлен упорядоченным VSA-вектором суффикса. Нулевой уровень сходства определяется максимальным фоновым совпадением на старых входах с округлением вверх. Пустое продолжение даёт ноль. Это лабораторная калибровка конкретной конструкции и явного запроса Give details. Общая интерпретация произвольных инструкций не проверена.
* На начале высказывания [SLL](../../../ziwago/cognition/language/coincidence_sll.py) проверяет совпадение источника Mesh со спайком его зоны на том же тике. [Запись](../../../ziwago/cognition/language/detail_trace.py) суммирует только активность окончательных зональных победителей по адресу ячейки modulo 64. Рекуррентный след сам по себе ничего не записывает. Для адреса j модуляция равна общей массе победителей плюс локальная масса j. После нормировки сохраняется сила запроса. Первое решение не получает добавочных признаков. До конца ответа доступны три независимых 64-мерных вектора. Носитель содержит сенсорные данные, его содержание невозможно реконструировать из одного растра. Роль коры здесь в разрешении и модуляции записи.
* [Локальное обучение](../../../tools/voice_detail_train.py) сопоставляет следы с размеченными полями учебных ответов. Разность косинусных сходств при одинаковом и различном содержании измеряется при изменении другого фактора. Оба поля должны иметь однозначные независимые соответствия, устойчивые при исключении каждой пары. Расписание чтения учится на отмеченных учителем местах артикля, предмета и времени. При генерации каждый коэффициент получается из текущей афференты и динамической истории. Длина правильного ответа, позиции, эталонные токены и маски словаря в генератор не передаются.
* На каждом живом шаге все 30 столбцов одной W конкурируют по 708 признакам. Обновляется локальная ridge-статистика W, без обратного распространения по организму. Прежняя статистика расширена нулевыми координатами после проверки всех 190 старых запросов. Это сохраняет старые наблюдения, но не гарантирует прежнего argmax при изменении W. Признаки скорости в телеметрии ограничены исходными четырьмя координатами.
* Свободный ответ идёт через Flat.pure_neural_generate_response с beam и branching 1, n-gram выключен, максимум 10 решений, до 6 дополнительных окон штатного восстановления. Внутри серии переносится состояние, после серии evaluation_context восстанавливает его. Сохранены сырые scores, события, причины остановок и полные тексты. Контроль выключения следа стартует в том же состоянии, после первого иного токена траектории могут разойтись. Отдельная подстановка на одном кадре сохраняет W, префикс, историю и два соседних поля. Она не доказывает результат гипотетического целого ответа.
* Старые контрольные серии измеряются на их исходных запросах в исходном порядке. Сравнение на сохранённых признаках до первой смены решения хранится отдельно от фактических новых ответов. Время остановки и EOS учитываются наряду с видимой строкой.

## Контроли разработки

Необязательная ветка в отдельной папке воспроизводит исходную ошибку назначения полей и промежуточные кандидаты. Для повторного пересчёта полного отчёта нужны также журналы этой ветки.

```powershell
foreach ($n in 42,43) { Invoke-VoiceDetailJob "capture$n" voice_detail_capture @("$n") }
Invoke-VoiceDetailJob fit_complete voice_detail_fit @()
foreach ($n in 42,43) { Invoke-VoiceDetailJob "speech$n" voice_detail_eval @("$n","detail") }
Invoke-VoiceDetailJob grouped voice_detail_consolidate @()
Invoke-VoiceDetailJob geometry voice_detail_recovery @()
Invoke-VoiceDetailJob align voice_detail_align @()
foreach ($n in 42,43) { Invoke-VoiceDetailJob "stable$n" voice_detail_eval @("$n","stable") }
Invoke-VoiceDetailJob audit audit_voice_details @("stable")
Invoke-VoiceDetailJob guard voice_detail_guard @()
foreach ($n in 42,43) { Invoke-VoiceDetailJob "transfer$n" voice_detail_transfer @("$n","stable") }
& $py -I -B tools/rescore_voice_details.py $d
```

В промежуточном stable относительная масса оценена офлайн из общей модуляции трёх векторов при известном постоянном сенсорном запросе. Итоговый direct обучен заново на прямых физических записях. У него нет обратного вычисления огибающей. Алгоритмы marginal и guard остаются численными контролями за пределами генератора.

## Расширение словаря и восстановление активности

Используются direct42 и direct43. Все опыты в этом разделе независимы от промежуточного stable. Сначала воспроизведите direct и его контрольные серии выше. Новые снимки создаются только в пустом месте. Лимит RAM каждой команды и реально измеренный пик сохраняются в её логе.

```powershell
foreach ($n in 42,43) { Invoke-VoiceDetailJob "growth$n" voice_detail_growth @("$n") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "adapt$n" voice_detail_adapt @("$n") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "arbor$n" voice_detail_delivery @("$n","last-arbor") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "cohort$n" voice_detail_delivery @("$n","last-cohort") }
foreach ($n in 42,43) { Invoke-VoiceDetailJob "phys$n" voice_detail_physiology @("$n") }
& $py -I -B tools/rescore_detail_state.py $d arbor
& $py -I -B tools/rescore_detail_state.py $d cohort
& $py -I -B tools/voice_detail_readiness.py $d
foreach ($n in 42,43) { Invoke-VoiceDetailJob "fork$n" voice_detail_fork @("$n") }
Invoke-VoiceDetailJob cycle43 voice_detail_cycle @("43")
```

* В [расширенной выборке](../../../tools/voice_detail_growth_data.py) каждое новое слово дано в пяти независимых учебных сценах с двумя вопросами. Вопрос во всех случаях содержит только the item. 16 отложенных запросов повторены в двух порядках на двух инициализациях. Полная W по всем ранее накопленным достаточным статистикам сравнивается с условной подгонкой по локальному полю. Расписание слов на оценке связано с парой участников. Сравнение старого и нового слова при фиксированных участниках проверяет часть этой зависимости.
* [Проверка синапсов](../../../tools/voice_detail_adapt.py) сворачивает два проверенных вектора на обучение одному событию. Выбирается поле с максимальной положительной разностью косинусных сходств для одинаковых и разных новых слов. Исключение любого одного события должно сохранять победителя. Для доступных строк F и закреплённых строк L решается (G_FF + λI) W_F = C_F − G_FL W_L. Здесь C уже центрирована по всему расширенному словарю. На инференсе все выходные ID конкурируют в одном умножении. При дообучении сохранённого selective ограничения остаются активны. Для другого типа знания следует начинать с полных статистик grown и заново определять вид пластичности.
* [Физический контроль](../../../tools/voice_detail_fork.py) повторяет исходные серии до начала каждого вопроса. Если исходная траектория дошла до последнего окна, из одного родительского состояния запускаются две независимые пробы. После каждой пробы восстанавливаются состояние и случайные числа. Путь без вмешательства обязан побитно воспроизвести баллы и растры. continuous-прогон last-arbor измеряет также последствия предыдущих вмешательств.
* [Цикл](../../../tools/voice_detail_cycle.py) использует одну общую серию из 16 запросов, затем четыре варианта продолжения. Обесточивается только никотиновый множитель FF на уровне колонки в отдельной пробе. Паузы подаются нулевым сенсорным входом через life.tick. Длина контроля бодрствования задаётся фактической длительностью сна. Счётчики фаз считаются по фазе на входе в тик. Выходные веса и память заморожены. Внешняя процедура консолидации большого организма сюда не входит.
* Восстановление контекста и отсутствие утечек проверяются в самих запусках. Запуск всех выбранных тестов выполняется отдельно, в окружении с pytest.

```powershell
$tests = Get-Content reports/speech/voice_detail_memory/all_tests.txt
python -B tools/limited_run.py --ram-pct 9 --cpu-pct 30 --log "$d/suite_extension.log" -- python -B -m pytest -q -p no:cacheprovider @tests
```

## Контроль соседнего решения

```powershell
foreach ($n in 42,43) { Invoke-VoiceDetailJob "transition$n" voice_detail_transition @("$n") }
Invoke-VoiceDetailJob preservation voice_detail_preservation @()
python -B tools/limited_run.py --ram-pct 9 --cpu-pct 30 --log "$d/transition_unit.log" -- python -B -m pytest -q -p no:cacheprovider tests/test_voice_detail_transition.py
& $py -I -B tools/rescore_detail_extension.py $d
```

Эти два численных контроля используют тот же исходный direct и сохранённые events_extension. В первом обновляются только позиции, в которых учитель подтвердил новый ID. Во втором добавлено одно следующее решение в том же ответе. Повторные соседние позиции считаются один раз. В обоих случаях обучению доступны все строки W. Эти обновления частичные. Файлы partial содержат только ID и W для аудита, их нельзя принимать за полностью обученный профиль. Индексы от начала учебной пары сохраняются в local_fit.partial. Пересчёт rescore_detail_extension.py нужно выполнять после этих команд.

## Проверить расширенный профиль вручную

В архиве есть конфигурация и веса малого профиля, BPE и ресурсы BA44. Для запуска используется среда проекта. Архив не включает установленные библиотеки, диалоговые корпуса и большой checkpoint. Опыты выполнялись с Python 3.14 в среде speech013r_py314. При выборе отдельной папки для воспроизведения замените путь model на путь к полученному grown43.pt.

```powershell
$profile = "reports/speech/voice_detail_memory/grown43.pt"
& $py -B tools/limited_run.py --ram-pct 11 --cpu-pct 30 --log "$d/expanded_demo.log" -- $py -I -B tools/mesh_voice.py ask $profile --max-tokens 10 --continuous --delivery last-cohort --prompt "Yesterday Tom sent John a key. Who received the item? Give details." --prompt "Today Lisa was sent a ring by Mary. Who sent the item? Give details." --prompt "Today David sent Tom a box. Who received the item? Give details." --prompt "Yesterday Jack was sent a card by Rose. Who sent the item? Give details."
```

Без параметра delivery действует обычный путь. Поле moved_column_ticks указывает, происходило ли вообще вмешательство. Не приписывайте ответы действию нового механизма при нуле переносов.

## Проверка и границы комплекта

[Окружение измерений](runtime.json) получено из метаданных окружения профилей. Для pytest использован установленный системный Python с тем же лимитером. [Сводка ресурсов](resources.json) сохраняет исходные строки лимитера, лимит Job Object и пик процесса в десятичных ГБ. Отсутствие строки завершения не приравнивается к успеху.

Сохранены промежуточные диагностические неудачи. В unit и detail_unit исправлены тестовые входы, в fit — проверка завершающей записи захвата. В suite обнаружились две устаревшие проверки агрегированного выхода и внешних логитов. В tests/test_v19_spiking_language.py они заменены проверками реальных событий Mesh, отсутствия обхода по агрегатам и локального обучения собственной ошибкой SLL. Полный список текущей выбранной серии — [all_tests.txt](all_tests.txt). Лог phys42 обрывается до конца серии. Для результата 42 использован полный повтор complete_phys42 с проверкой исходных решений, для 43 полный phys43. Логи ранних запусков относятся к предшествующим редакциям инструментов. Повторять ошибки для воспроизведения текущего результата не требуется.

Для сборки из каталога исходного исследования используется tools/package_voice_details.py. Архив содержит SHA256.json с контрольными суммами файлов. Пересчёт агрегатов выполняется в отдельной копии или новом каталоге эксперимента, поскольку скрипты не перезаписывают прежние записи.
