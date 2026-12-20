# Следующий решающий эксперимент перед production-интеграцией

## Решение, которое должен изменить эксперимент

Выяснить, переносится ли преимущество четырёх последних физических Mesh-кадров с контролируемой композиционной задачи на production-контур SLL → Mesh → свободный текстовый decoder. Прямой механизм-кандидат — межтокенное окно до четырёх реальных кадров. Centering — второй, отдельный фактор; не смешивать эффекты. В лаборатории пока нельзя утверждать, что окно уже существует в production: production SLL усредняет кадры одного IntegratedOrganism.present dwell, но не передаёт предыдущие token frames.

## Протокол

1. Создать disposable экземпляр текущего IntegratedOrganism/MoECortex/SpikingLanguageLoop без рабочего checkpoint. Зафиксировать начальные веса, источники случайности, часы, chemistry state и hashes. Для парных ветвей восстановить один и тот же before-image и один и тот же токеновый ввод.
2. Разбить корпус с настоящим tokenizer проекта на train / adapt / untouched test по шаблонам и сочетаниям содержания, а не по случайным соседним токенам. Проверить, что каждый test target есть в выученном decoder vocabulary. Forward не получает target; target поступает только в отдельный scorer/после predict. Сохранить test labels за пределами runner до закрытия logits.
3. Сравнить последовательно три ветви: production_dwell (текущий контракт), window4 (те же реальные Mesh ticks, последние ≤4 кадра на SLL forward), window4_centered (тот же window + train-only mean без масштаба). W/E/T/mesh и химия синхронны между ветвями; сначала frozen-forward, потом копии learner с текущим SLL.learn. Не включать Z candidate в первичную матрицу.
4. Для каждой генерации начать пустую последовательность, подать prompt, затем возвращать только реально выбранный token. Окно очищается на новом prompt и входит в branch snapshot. Требовать свежий event в текущем dwell перед token commit; прошлые кадры не считаются новым событием. В live learning window не использовать forward-only snapshots: eligibility и chemistry должны пройти собственную проверку до отдельного обучения.
5. Мерить paired held-out top-1, NLL, exact generation (вся последовательность, не только EOS), полезные завершённые ответы, stale/eventless emission, число физических тиков, задержку, peak RAM/VRAM, идентичность выбранного Mesh path и weight hash. Сохранять logits/stream frames/event ledger и exact input/output prefixes.

## Условия решения

- Сначала оценить window4 против production_dwell. Развивать окно, только если преимущество повторяется на обоих заранее заданных seed и на нетронутых комбинациях/семействах; NLL отдельно от top-1 и свободной генерации. Улучшение только NLL не засчитывать как восстановление речи.
- Сравнить centering только после окна на тех же парах. Center — среднее eventful TRAIN features, train IDs и версия features обязательны; ни adapt, ни test не участвуют в fit.
- Требовать ноль генераций без свежего события, ноль target leakage, точное восстановление branch history и неизменность источников весов в frozen-части.
- Если окно не переносит прирост в естественный tokenizer/тексты, не переносить его из-за результатов синтетической задачи. Если переносит, следующий отдельный шаг — causal eligibility по тем же frame IDs и chemistry snapshots, потом акустика/память/полный организм.

## Подготовленный code candidate

* [token_frame_window.py](candidates/token_frame_window.py) — малый forward-only ring-buffer с monotonic tick IDs, prompt reset, branch-safe явным state, и отдельным fresh-event gate. Он намеренно не содержит chemistry/eligibility и поэтому не допускается к SLL.learn.
* [centered_sll.py](candidates/centered_sll.py) — train-only center fit без меток, subclass hook применяется одинаково в predict и learn, eventless остаётся нулём; выключен по умолчанию и экспортирует явное branch state.
* Существующий [night_runtime.py](../lab/night_runtime.py) остаётся воспроизводимым runner-ом контролируемого Mesh/SLL теста; production-организм/чекпоинт он не подменяет.

## Какие данные нужны до запуска

Corpus tokenizer IDs и фиксированные split IDs; подтверждение достаточного train support для каждой целевой формы; точное описание sequence boundary и target provenance. Перед первым модельным запуском архитектор должен зарезервировать отдельный запуск, защищённый limiter/watchdog, и утвердить ресурсный бюджет. Ночная матрица использовала восемь основных слотов; никакой резерв для этого будущего исследования не расходуется задним числом.
