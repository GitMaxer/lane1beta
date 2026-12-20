# Ночной план: от временной ёмкости к языковой генерации

## Исходная информация архитектора

- S015R/S016R/S017: настоящий SLL credit доставляется в Mesh, зональное локальное обучение помогало на части seed; наиболее сильный случай 96/96 последовательностей. Не было доказательства автономной речи.
- S018R: interference существует в данном тесте, но точная CE-производная и локальный кандидат не дали композиционного навыка. S019R: Max/L2/Mass 2400 настоящих forward; L2 уменьшил readout NLL, но качество не воспроизвелось. Не выбирать L2 для production.
- Архив S019R независимо проверен (111 SHA entries, CRC, 2425 trace records, report identical). Из 384 исходных Max full-trajectory evaluation/calibration rows и 256 reset rows создан `reference/s019r_max_frames.jsonl` с двумя seed параметров (642 строки). Все физические кадры вместо одного при неизменных Z/R/E/T: heldout/reserved 24/64→46/64, 25→44, 33→64, 30→64. Суммарно 112/256→218/256. Last feature parity с архивом <=1e-6. Это NumPy readout с раздельной train-only ridge калибровкой, не настоящий новый forward. Reset остаётся 16/64; временное окно явно сохраняет порядок. Это результат harness/probe; не утверждение, что production отбрасывает все кадры.
- Микрокорпус (`language_corpus.json`): 24 словных токена, 10 выходных токенов. 12 train, 6 adapt, 6 test контекстов. Каждый noun присутствует в train с одним субъектом; тестовая комбинация с другим не обучалась. Цели после двух исходных слов: verb, adverb, EOS. Пример «я книгу читаю дома .». Случайный фиксированный двухзональный кодбук 24 уникальных двухспайковых паттерна, НЕ tokenizer организма. Не передавать label в forward. Нет маски допустимых по грамматике токенов; всегда один общий output vocab (10). Не давать agent выдавать грамматику как inference.
- Offline cold pilot: обычный проектор с LR=.1, mod=.65 за 6 эпох в обеих конфигурациях предсказывал только частотный класс достаточно часто для результата 12/36 train и 6/18 на каждом eval, 0 полных продолжений. Даже train-only ridge initialization деградировал после 4 эпох обычного обучения. Это не real runtime. Проверка fixed train mean: ||mu||=.949/.963, centered RMS=.333/.293. Устранение common-mode в offline exploratory опытах позволило сохранить существенно больше ответов, но не гарантирует обобщение. Никакой автоматической интеграции.

## Ночной маршрут (временные интервалы — ориентиры для локального агента)

| Рабочий блок | Содержание | Результат к утру |
|---|---|---|
| 0–0.5 ч | Проверка bundle, лёгкие targeted tests, mock once, source map, ресурс. | Готовый защищённый runtime. |
| 0.5–2 ч | Capacity A/B, 192 physical trajectories на seed +32 actual controls, одинаковые состояния для last/window. | Решение, стоит ли менять Mesh или сперва пользоваться SLL temporal interface. |
| 2–4 ч | Language A/B: train-only raw readout, fixed-centered readout, centered+Z. 4 epochs×36 examples×3 arms на seed, actual SLL.learn. | Причина сохранения/потери токенных решений, свободное продолжение фразы. |
| 4–5.5 ч | Cold A/B: zero W, ordinary / centered / balanced task_mod. 4×36×3 на seed. | Понять initial learning и частотный коллапс. |
| 5.5–7 ч | Retention A/B: 36 новых наблюдаемых примеров, с/без 36 старых replay. W-only. | Оценка forgetting и эффективности replay; не автономное обучение. |
| 7–9 ч | Разбор реальных данных, карта production call sites, lab-only кандидаты, независимые offline уточнения. | Готовая реализация перехода и утренний эксперимент. |
| 9–10 ч | Упаковка, MORNING_DECISION, выбор минимальных вмешательств. | Evidence ZIP, краткая сводка, готовый следующий launcher. |

Реальные model-jobs короткие (каждый ограничен 120 с), поэтому не трать оставшееся время на искусственное заполнение графика. Если готовы данные и инженерные решения — закончить раньше. Если blocked, сделать максимум осмысленной offline работы, не трогать production. Время определяется global session marker, не сбрасывать. План фиксируется в `lab/night_plan.json`.

## Что реализовано в новой лаборатории

### Temporal event readout

Сравнение `last` / `window` (до четырёх физических кадров) в том же SLL, те же E/T, те же Mesh weights, тот же Max, одна реальная физическая траектория на обе views. Для multi-frame берём только действительные `ZoneEventFrame` с возрастающими ID. Eventless кадры маскируются действующим SLL. Не выдавать recurrent mass за новые spikes. Reset-control отдельный реальный replay.

### Common-mode centering

`CenteredSLL` — изолированный подкласс, `f_centered = f_raw - mean_train`, при eventless оставляет ноль. Среднее один раз вычисляется на исходных train-признаках, заморожено; никакой адаптации по test. `learn()` и `predict()` унаследованы из production. Производная по f единичная (фиксированное вычитание); legacy VJP нормализации остаётся legacy, OFF. Проверяется настоящий raw credit по centered logits. В cold branch W нулевой, даже если fixed mean получено на train forward (это unsupervised calibration, не fully cold whole-organism). Балансировка `task_mod=min(2.5, .65*N/(K*count(target)))` только для cold_window_balanced; train frequency, без output mask.

### Zonal eligibility + native language credit, multi-frame

На каждом реальном physical tick скалярный trace S014 с destination-diagonal carry, zonal winner, row-stochastic active-edge tangent. Кредит суммируется только по фактическим decoder tick IDs. Норму raw credit не заменять эталоном и не делить дополнительно. В новом **явно указанном** локальном update `deltaZ = .005*.65/4 * tangent(sum(e_t*c_t))`, один denominator=4 в learning rate, cap .002 на пример, total path cap .128. Не форсируем matched budget. `SLL.learn` настоящий; disposable Mesh.learn, E/T/R updates отбрасываются; переносится native W и candidate Z только в соответствующей ветви. Данная схема не является полным e-prop или production learning. `W-only` сохраняет только фактический native projector update. Это причинная интервенция с frozen E/T/R, не полноценное end-to-end обучение. Все веса до/после каждого обучения сохраняются в малом trajectory NPZ.

### Free generation и ledger

`stream_generation()` принимает только два prompt token IDs. Внутри одна реальная Mesh-сессия без reset между предсказаниями, frame ring <=4, настоящий SLL logits, argmax, feedback выбранного токена, остановка EOS или 4 output. Никакого teacher forcing; expected сравнивается снаружи. `eval` отдельно использует истинные префиксы (teacher forcing). `event_ledger.py` — отдельный pure Python integration candidate с stream/tick/token/version IDs, свежим event и commit наблюдаемой цели. Не установлен в production. Ночная retention — наблюдаемая supervised adaptation, а не обучение на собственной выдаче.

## Инженерное правило выбора следующего шага

1. Если window стабильно улучшает реальные композиционные readout, не увеличивать Mesh complexity до проверки правильного event routing. Если эффекта нет — проверить потерю при источнике событий/temporal bins, а не бесконечно менять fusion.
2. Если raw W учится плохо, centered W сохраняет/улучшает решения — готовить candidate readout-centered patch, но обязательно проверить на независимом корпусе перед production. Если center не помогает, анализ классов, norm и калибровки; не перебирать temperature на test. Если centered+Z не лучше centered W, пока оставить Z frozen, сохранить eligibility как кандидат для следующих этапов.
3. Если teacher-forced точность растёт, а free generation нет, локализовать первую ошибку rollout, EOS, влияние history/feedback. Это важнее средней NLL.
4. Retention измерять lost/gained IDs old/new, free generation, число экспозиций и ресурс. Не считать replay гарантией или self-learning.
5. Следующий настоящий language gate — существующий tokenizer Ziwago, реальные cortical events и строго ограниченный корпус с разделёнными train/validation/test, без внешнего LLM, без full checkpoint пока resource gate не позволяет безопасно. Сформировать утренний lab-only план и diff, не выполнять production интеграцию.

## Последний offline pilot архитектора (финальная конфигурация плана)

`review/offline_final.json` и `offline_final.log`: два offline seed 20263200/20263201, persistent NumPy replay, imitation native W update (НЕ настоящий SLL.learn), окончательные arms и расписания. Test token top-1 из 18 / free generation из 6:

| Arm | Seed 20263200 before→after | Seed 20263201 before→after |
|---|---|---|
| window_W | 11→6; 1→0 | 12→6; 2→0 |
| center_W | 11→13; 1→2 | 12→12; 2→2 |
| center_WZ | 11→13; 1→2 | 12→12; 2→2 |
| cold_window | 1→6; 0→0 | 1→6; 0→0 |
| cold_center | 1→10; 0→1 | 1→11; 0→2 |
| cold_window_balanced | 1→8; 0→1 | 1→3; 0→0 |

Centering заслуживает actual runtime проверки. Дополнительная Z-пластичность в этих пилотах не дала явного преимущества. Никакого изменения плана по runtime/test outcomes. Mock workflow на runtime seed A проверен до реального запуска и не считается независимым научным доказательством; заранее фиксированное сравнение actual runtime всё ещё нужно.
