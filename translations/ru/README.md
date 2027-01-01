<p align="right"><a href="../../README.md">English</a> &nbsp;·&nbsp; <strong>Русский</strong></p>

[![SDO Lab — Lane 1 Beta · Spiking Digital Organism](../../docs/media/lane-1.webp)](https://lane.digital-spik-1411.chatgpt.site/)

<p align="center">
  <a href="https://lane.digital-spik-1411.chatgpt.site/#lab/42"><strong>Открыть запись</strong></a> &nbsp;·&nbsp;
  <a href="https://lane.digital-spik-1411.chatgpt.site/#architecture/answer">Архитектура</a> &nbsp;·&nbsp;
  <a href="../../docs/STATUS.md">Результаты</a> &nbsp;·&nbsp;
  <a href="../../docs/wiki/Russian-Overview.md"><strong>Научная Wiki</strong></a> &nbsp;·&nbsp;
  <a href="https://lane.digital-spik-1411.chatgpt.site/#partnership">Сотрудничество</a>
</p>

# Lane 1 · цифровой организм

**Может ли запас энергии изменить ответ сети при тех же весах и том же вопросе?**

[SDO Lab](https://lane.digital-spik-1411.chatgpt.site/#about) — некоммерческая лаборатория, которая исследует рекуррентные спайковые сети. **Lane 1** — первая модель на архитектуре **Lane**. Между шагами генерации она сохраняет внутреннее состояние. Следующий токен зависит от того, какие нейроны послали импульсы и когда это произошло.

Наша цель — создать цифровой организм, способный непрерывно учиться и развиваться. Мы изучаем, как связь физиологии, памяти и речи может помочь ему адаптироваться к новым условиям и находить неожиданные решения.

## Один ответ за 34 тика

> **Вопрос**　What do neurons transmit?
>
> **Lane 1**　`electrical... electrical..`

Для этой записи компактную версию Lane 1 обучили на одной паре «вопрос — ответ» и повторили тот же вопрос. В ответе сохранены повторы и пунктуация. [Запись можно разобрать по тикам в браузере](https://lane.digital-spik-1411.chatgpt.site/#lab/40) без установки и загрузки весов.

[![На тике 40 выбран первый токен electrical. На тике 42 зарегистрирован пик в 110 спайков. На тике 68 выбран конец ответа. Уровень ATP снижается, аденозина — растёт.](../../docs/media/response.svg)](https://lane.digital-spik-1411.chatgpt.site/#lab/42)

Первое `electrical` появилось на [тике 40](https://lane.digital-spik-1411.chatgpt.site/#lab/40). Пик активности пришёлся **на два тика позже**. Из 110 спайков 89 зарегистрированы в колонке C1 и 21 в C2. На [тике 68](https://lane.digital-spik-1411.chatgpt.site/#lab/68) сеть выбрала EOS — конец ответа.

За это время средний уровень ATP снизился, а аденозина вырос. Чтобы установить, влияет ли это на выбор слова, нужно повторить запрос при фиксированных весах и целенаправленно изменить один параметр состояния.

<details>
<summary>Данные записи и расчёт графика</summary>

Запись от 27 декабря 2026 года на [ревизии 1a05553](https://github.com/GitMaxer/lane1beta/commit/1a055539cb67f38c68f983d349c4dc9464847e33) · 4 колонки × 128 нейронов · seed 42 · [условия записи](https://lane.digital-spik-1411.chatgpt.site/capture.txt).

- В [журнале JSONL](https://lane.digital-spik-1411.chatgpt.site/lane-1-4x128.jsonl) каждый столбец показывает длину массива `spikes` в записи `type=tick`. Сумма за тики 35–68 составляет 701 спайк. Список `active` задаёт наблюдаемые колонки. По остальным колонкам вывод о молчании сделать нельзя.
- Кривые показывают средние значения `atp` и `ado` по четырём колонкам на каждом тике. У каждой кривой своя шкала. Один тик равен 1 мс модельного времени.
- Строка токенов построена по `choice.tick`, `choice.piece` и `choice.token`. Восемь решений включают семь токенов текста и EOS (`50256`). Итоговая строка взята из `final.text`, причина остановки — `final.reason = learned_eos`.

</details>

## Архитектура

[![Запрос и память задают контекст. События Cortex и NeuroMesh поступают в Coincidence SLL. Выбранный токен дополняет контекст следующего шага.](../../docs/media/architecture.svg)](../../docs/ARCHITECTURE.md)

На каждом тике таламус направляет сигналы в активные колонки коры. Внутри шага Cortex модуль **NeuroMesh** объединяет события из разных зон. **Coincidence SLL** учитывает, какие события совпали во времени, и через `w_projector` вычисляет оценки токенов. Выбранный токен дополняет уже написанную часть ответа.

Основной класс Lane 1 в коде называется [`Flat`](../../ziwago/organism/flat.py), а пакет — `ziwago`. Режим запроса и настройки памяти, химии и пластичности определяют, какие из показанных ниже связей активны на каждом шаге.

<details>
<summary>Модули и обратные связи</summary>

```mermaid
flowchart TD
    Input["Текст / сенсорный вектор"] --> Query["Lane 1 · подготовка запроса и полюсов"]
    Query --> Life["IntegratedOrganism · физический тик"]
    Chem["Физиология и зональная химия"] --> Life
    Life --> Relay["Таламус FO/HO, TRN, маршрутизация"]
    Relay --> Cortex["MoE · активные колонки, дендриты, FF/FB/REC"]
    Life --> Cortex
    Cortex --> Mesh["NeuroMesh · интеграция зональных событий"]
    Mesh --> Frames["События Mesh и зональные кадры"]
    Cortex --> Frames
    Frames --> SLL["Coincidence SLL · временные признаки → w_projector"]
    SLL --> Token["Оценки токенов → выбор"]
    Cortex --> Feedback["L5/L6, рабочее пространство, AST, межоцепция"]
    Feedback --> Life
    Life --> Chem
    Life --> Hippo["Гиппокамп · эпизодическое состояние"]
    Query --> Context["Контекст · readout, TDR, эпизоды, BA44, CA3 при доступности"]
    Hippo --> Context
    Context --> Drive["Lane 1 · сборка контекста и передача в Mesh"]
    Query --> Drive
    Drive --> Life
    Token --> Prefix["Префикс следующего токена"]
    Prefix --> Drive
```

`CorticalSynapticMesh.integrate()` вызывается внутри шага Cortex. Контекст памяти и синтаксиса влияет на вход до декодирования. Их оценки не прибавляются к выходу SLL отдельным слагаемым. Обратная связь колонок и химия влияют на последующие тики. См. [архитектуру](../../docs/ARCHITECTURE.md).

</details>

<details>
<summary>Генерация одного ответа и условия остановки</summary>

```mermaid
flowchart TD
    Prompt["Запрос"] --> History{"Запрос наблюдаемой истории?"}
    History -->|да| Recall["Ответ из журнала диалога, без декодера"]
    History -->|нет| Prep["Lane 1 · BPE, VSA, подготовка запроса"]
    Prep --> Cue["Контекст · запрос, префикс, доступная память и синтаксис"]
    Cue --> Window["SLL вызывает физическое окно IntegratedOrganism"]
    Window --> Events["Кора → NeuroMesh → временные кадры"]
    Events --> Read["SLL · признаки → w_projector"]
    Read --> Valid{"Есть валидное событие и распределение?"}
    Valid -->|нет| Stop["Остановка с причиной"]
    Valid -->|да| Pick["Выбор токена / ветви"]
    Pick --> End{"EOS или предел длины?"}
    End -->|нет| Prefix["Обновить префикс и динамическое состояние"]
    Prefix --> Cue
    End -->|да| Reply["Декодировать ответ и сохранить состояние ветви"]
```

`pure_neural_generate_response()` использует `_language_token_distribution()` и `_language_token_components()`. Отсутствие событий, некорректные logits, EOS и лимит длины различаются в диагностике. Запрос истории диалога имеет отдельный путь наблюдаемой памяти. Режимы подготовки запроса и дополнительные окна восстановления включаются явно.

</details>

<details>
<summary>Бодрствование, обучение и сон</summary>

```mermaid
flowchart TD
    Wake["Бодрствование"] --> Tick["IntegratedOrganism.tick · 1 мс"]
    Tick --> Sense["Химия, таламус, гиппокамп, Cortex / Mesh"]
    Sense --> Observe["Наблюдения, обратная связь, нагрузка"]
    Observe --> Gate{"Пластичность разрешена?"}
    Gate -->|да| Learn["Локальные обновления по доступному кредиту"]
    Gate -->|нет| State["Продолжение динамики без обучения"]
    Learn --> State
    State --> SleepGate{"Переход фазы по состоянию?"}
    SleepGate -->|нет| Tick
    SleepGate -->|да| Sleep["NREM / SWS / REM по фазе и условиям"]
    Sleep --> Replay["Допущенные replay / консолидация, если доступны"]
    Replay --> Wake
```

Генерация не запускает полный цикл сна на каждом токене. Внешнее обучение и перенос пакетов описаны в [протоколах](../../docs/PROTOCOLS.md). Они требуют отдельной проверки нативного контура.

</details>

<details>
<summary>Где проверять и обновлять схемы в коде</summary>

| Граница | Источник |
|---|---|
| Подготовка, окно, выбор и остановка | [flat.py](../../ziwago/organism/flat.py) — `_prepare_language_query`, `_language_token_components`, `_language_token_distribution`, `pure_neural_generate_response` |
| Часы, химия, память, обратная связь | [integrated.py](../../ziwago/organism/integrated.py) — `tick`, `present`, `present_fast` |
| Колонки и события Mesh | [moe_cortex.py](../../ziwago/cortex/moe_cortex.py) — `SparselyGatedCorticalMoE.step`, `CorticalSynapticMesh.integrate` |
| Признаки и локальный кредит | [spiking_language.py](../../ziwago/cortex/spiking_language.py), [coincidence_sll.py](../../ziwago/cognition/language/coincidence_sll.py) |

При изменении маршрута, владельца состояния, условий пластичности или остановки обновляйте соответствующую схему вместе с кодом. Проверяйте фактические вызовы и флаги. Результаты измерений храните в [STATUS](../../docs/STATUS.md).

</details>

## Перенос на новые примеры

**Назвать цвет и определить, какому предмету он принадлежит, — разные задачи.** В отдельном [эксперименте на CPU](../../reports/research/native_full_vocab_retention/README.md) сравнили два способа обучения выходной матрицы `W`. При генерации Lane 1 выбирала из всех **50 257 токенов** словаря GPT-2 BPE. Для зачёта требовалось самостоятельно выдать точный ответ и завершить его токеном EOS.

[![На новых формулировках A метод Ridge дал 1 точный ответ из 2, CE — 2 из 2. На B оба дали 2 из 2. На вопросах о ролях R результат составил 2 из 4 и 0 из 4 соответственно.](../../docs/media/heldout.svg)](../../reports/research/native_full_vocab_retention/README.md)

В заданиях **A** и **B** назван один цвет. В **R** нужно различить цвета двух предметов.

> The blanket is green and the window is yellow. State the color of the blanket.

Затем о той же сцене задают вопрос про окно. После этого цвета меняют местами и повторяют оба вопроса.

| Одеяло / окно | О чём вопрос | Цель | Ridge | CE |
|---|---|---|---|---|
| green / yellow | одеяло | `green` | `yellow` | `""` |
| green / yellow | окно | `yellow` | `yellow` | `""` |
| yellow / green | одеяло | `yellow` | `yellow` | `""` |
| yellow / green | окно | `green` | `yellow` | `""` |

На обучающих примерах R оба метода дали **4/4** точных ответа. На новых предметах Ridge четыре раза выдал `yellow`, а CE каждый раз сразу выбрал EOS (`""`). У каждого метода **0 из 2** пар, где оба ответа верны. В этом опыте перенос связи между предметом и цветом подтвердить не удалось.

<details>
<summary>Условия сравнения, все ответы A и B и исходные данные</summary>

[Ревизия fe508f8](https://github.com/GitMaxer/lane1beta/commit/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267) · 4 колонки × 256 нейронов · seed 71 · панель `tiny` · этап A+B+R. Обучение `W` проходило вне организма, затем ответы генерировал сам организм. Здесь проверялись восемь отложенных примеров при одном значении seed. Они не дают общей оценки языковых способностей.

| Задание | Ожидалось | Centered Ridge | Frozen-competitor CE |
|---|---|---|---|
| A · цвет ленты | `green`, `yellow` | `green`, `orange` | `green`, `yellow` |
| B · цвет воздушного змея | `orange`, `purple` | `orange`, `purple` | `orange`, `purple` |

- [Сценарий эксперимента](../../tools/probes/native_full_vocab_retention.py) и [команды воспроизведения](../../reports/research/native_full_vocab_retention/README.md).
- [Журнал ответов](../../reports/research/native_full_vocab_retention/full-vocab-4x256.jsonl.gz) — этапы `ABR_centered_ridge` и `ABR_frozen_competitor_ce`, поля `rows[].observed_output`, `rows[].exact_eos` и `rows[].finish_reason`.
- [Сводка](../../reports/research/native_full_vocab_retention/summary.json) — в `full_vocabulary.summary.comparison.cumulative_ABR` для каждого метода см. `performance`. Для `A_heldout`, `B_heldout`, `R_heldout` и `R_train` взяты `exact_eos` и `attempts`, для `role_heldout` — `same_scene_both_exact` и `same_scene_pairs`.

</details>

## Быстрый старт

Для просмотра достаточно [интерактивной лаборатории](https://lane.digital-spik-1411.chatgpt.site/#lab). Чтобы изучить код локально, понадобятся Git и Python 3.11 или новее. Следующие команды устанавливают зависимости для CPU в виртуальное окружение и открывают справку. Чекпоинт не нужен.

```bash
git clone https://github.com/GitMaxer/lane1beta.git
cd lane1beta
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m ziwago --help
```

В Windows PowerShell для активации окружения используйте `.\.venv\Scripts\Activate.ps1` вместо `source .venv/bin/activate`.

<details>
<summary>Справка по обучению и проверка установки</summary>

```bash
python -m training.native.run_ziwago_v19 --help
python tools/prepare_trace_corpus.py --help
python -m training.trace_first.train_trace_first --help
python -m training.readout.slot_reintegration_candidate --help
```

Для проверки в чистой копии репозитория подготовьте файлы Wave42 и соберите список тестов, как в [GitHub Actions](../../.github/workflows/tests.yml).

```bash
python -m tools.probes.prepare_wave42_release_source_qualification --record wave42-release-01d21b2
python -m pytest tests -q --collect-only
python -m pytest tests/test_archive_boundary.py -q
```

</details>

Перед экспериментами прочитайте [правила лаборатории](../../AGENTS.md). На Windows запускайте тяжёлые процессы через [limited_run.py](../../tools/limited_run.py). Явно указывайте источник и новый путь для результатов. Не перезаписывайте мастер-чекпоинт.

## Путеводитель по проекту

| Хочу понять | Куда смотреть |
|---|---|
| Как связаны спайки, память и речь | [Архитектура](../../docs/ARCHITECTURE.md) · [Интерактивная карта](https://lane.digital-spik-1411.chatgpt.site/#architecture) |
| Как обучать отдельные модули | [Тренеры и режимы запуска](../../training/README.md) |
| Как проверить перенос и восстановить состояние | [Протоколы](../../docs/PROTOCOLS.md) |
| Какие результаты воспроизводятся и где остаются ограничения | [Журнал измерений](../../docs/STATUS.md) · [Проверка Wave42](../../docs/archive/PRIMARY_RELEASE_WAVE42_QUALIFICATION_2026-12-28.md) |

Снижение ошибки внешнего тренера само по себе не подтверждает, что организм усвоил знание. После переноса в точную копию исходного состояния мы отдельно проверяем свободный ответ, сохранность прежних навыков, дальнейшую пластичность и возможность отката.

**Присоединиться к SDO Lab** · Если вы хотите предложить эксперимент, проверить результат или помочь с разработкой, [напишите нам](https://lane.digital-spik-1411.chatgpt.site/#partnership). Ошибки в коде и воспроизводимые примеры можно [обсудить на GitHub](https://github.com/GitMaxer/lane1beta/issues).

## Лицензия

Собственный исходный код Lane 1 (Ziwago) предоставляется по [PolyForm Noncommercial License 1.0.0](../../LICENSE) (SPDX `PolyForm-Noncommercial-1.0.0`). Это лицензия с доступным исходным кодом (source-available). Она не соответствует критериям open source OSI. Она разрешает использование, модификацию и распространение кода в пределах своих условий, включая предусмотренные лицензией некоммерческие исследования. Для использования за пределами разрешённых целей требуется отдельное разрешение правообладателя. Коммерческие лицензии обсуждаются с владельцем проекта через GitHub.

Согласно [NOTICE](../../NOTICE), лицензия не распространяется автоматически на веса, чекпоинты, обученное состояние, датасеты, корпуса, ресурсы токенизации, сгенерированные ответы, результаты экспериментов, отдельную архивную лабораторию SpikingConnectome и сторонние материалы. Лицензии сторонних компонентов сохраняют силу.

## Архив отдельной лаборатории

[SpikingConnectome (архив)](../../docs/archive/connectome/README.md) сохранён отдельно. Его код, CLI, тесты, токенизаторы и исторические результаты не являются частью Lane 1 и не запускаются из стандартного тестового набора. Общие низкоуровневые компоненты Lane 1 остались на месте.
