# Ziwago / Lane1 — Flat digital organism

**Активный проект:** живой рекуррентный спайковый организм Flat. Его знания приобретаются внешним модульным обучением и передаются в точный исходный организм по проверяемому контракту. Нативная жизнь, память, причинная физиология и речевой выход не заменяются внешним декодером.

## Каноническая документация

- [AGENTS.md](AGENTS.md) — границы активной лаборатории, правила безопасности и измерений.
- [Архитектура](docs/ARCHITECTURE.md) — Flat, Cortex, NeuroMesh, SLL, память и физические тики.
- [Протоколы](docs/PROTOCOLS.md) — native capture, внешний тренер, перенос, метрики и допуски.
- [Статус](docs/STATUS.md) — проверенные измерения и незакрытые ограничения.
- [Training](training/README.md) — организованные по направлениям внешние и нативные тренеры, режимы и совместимые точки запуска.

В активную ветку интегрированы Wave14–15 и минимальное исправление обратимого native capture (Wave21). Исходный checkpoint и результаты незавершённых GPU-экспериментов остаются отдельными; новая идентичность исходников требует собственной нативной проверки. Субсистемная parity, синтетические fit-тесты и падение loss не доказывают осмысленную свободную генерацию или успешную ассимиляцию. Критерии — нативный речевой выход, удержание знания, совместимость и продолжение жизни. Прежние результаты другой лаборатории не относятся к Flat.

## CAM-Dynamics (исследовательская ветка)
Отдельный opt-in набор 12 механизмов с тестами: CA3, пластичность, контекст, сжатие, отклик и replay. `python -m ziwago.research references` — воспроизводимый CPU reference. `python -m ziwago.research native --help` — только exact-anchor диагностика на отделённой копии. [Границы и запуск](docs/archive/CAM_DYNAMICS_2026-12-27.md). Это не новый принятый checkpoint и не доказательство осмысленной речи. Phase VIII: [диагностика достижимости контекстной границы](docs/archive/CAM_PHASE8_DIRECTIONAL_2026-12-27.md) на фактических нативных координатах, без загрузки обученного декодера. Phase IX: [согласованное контекстное обучение и rehearsal](docs/archive/CAM_PHASE9_MATCHED_CONTEXT_2026-12-27.md). Phase X: [направленная согласованность и упорядоченная сенсорная связь](docs/archive/CAM_PHASE10_DIRECTION_COHERENCE_2026-12-27.md). Phase XI: [локальный направленный кредит и защищённое обновление](docs/archive/CAM_PHASE11_AXIS_CREDIT_2026-12-27.md). Phase XII: [баланс парного среднего смещения](docs/archive/CAM_PHASE12_PAIR_BALANCE_2026-12-27.md). Phase XIII: [совместный защищённый локальный кредит](docs/archive/CAM_PHASE13_JOINT_CREDIT_2026-12-27.md).

## Активные точки входа

Сначала ознакомиться с AGENTS.md; тяжёлые процессы на Windows запускать через tools/limited_run.py. Использовать явно заданный источник и новые выходные пути; не перезаписывать master.

    python -m ziwago --help
    python -m training.native.run_ziwago_v19 --help
    python tools/prepare_trace_corpus.py --help
    python -m training.trace_first.train_trace_first --help
    python -m training.readout.slot_reintegration_candidate --help
    python -m pytest tests -q --collect-only

## Схемы активного Flat

Схемы описывают границы и связи текущего кода. Стрелки показывают передачу данных или состояния, а не обязательное выполнение каждого модуля на каждом токене. Настройки пластичности, химии, памяти и режима запроса определяют активные ветви.

### Wiring модулей

```mermaid
flowchart TD
    Input["Текст / сенсорный вектор"] --> Query["Flat: подготовка запроса и полюсов"]
    Query --> Life["IntegratedOrganism: физический тик"]
    Chem["Физиология и зональная химия"] --> Life
    Life --> Relay["Таламус FO/HO, TRN, маршрутизация"]
    Relay --> Cortex["MoE: активные колонки, дендриты, FF/FB/REC"]
    Life --> Cortex
    Cortex --> Mesh["NeuroMesh: интеграция зональных событий"]
    Mesh --> Frames["События Mesh и зональные кадры"]
    Cortex --> Frames
    Frames --> SLL["Coincidence SLL: временные признаки → w_projector"]
    SLL --> Token["Оценки токенов → выбор"]
    Cortex --> Feedback["L5/L6, рабочее пространство, AST, межоцепция"]
    Feedback --> Life
    Life --> Chem
    Life --> Hippo["Гиппокамп: эпизодическое состояние"]
    Query --> Context["Контекст: readout, TDR, эпизоды, BA44, CA3 при доступности"]
    Hippo --> Context
    Context --> Drive["Flat: сборка контекста и передача в Mesh"]
    Query --> Drive
    Drive --> Life
    Token --> Prefix["Префикс следующего токена"]
    Prefix --> Drive
```

`CorticalSynapticMesh.integrate()` вызывается внутри шага Cortex. Контекст памяти и синтаксиса влияет на вход до декодирования; отдельного добавления их logits к выходу SLL нет. Обратная связь колонок и химия влияют на последующие тики. См. [архитектуру](docs/ARCHITECTURE.md).

### Генерация одного ответа

```mermaid
flowchart TD
    Prompt["Запрос"] --> History{"Запрос наблюдаемой истории?"}
    History -->|да| Recall["Ответ из журнала диалога, без декодера"]
    History -->|нет| Prep["Flat: BPE, VSA, подготовка запроса"]
    Prep --> Cue["Контекст: запрос, префикс, доступная память и синтаксис"]
    Cue --> Window["SLL вызывает физическое окно IntegratedOrganism"]
    Window --> Events["Кора → NeuroMesh → временные кадры"]
    Events --> Read["SLL: признаки → w_projector"]
    Read --> Valid{"Есть валидное событие и распределение?"}
    Valid -->|нет| Stop["Остановка с причиной"]
    Valid -->|да| Pick["Выбор токена / ветви"]
    Pick --> End{"EOS или предел длины?"}
    End -->|нет| Prefix["Обновить префикс и динамическое состояние"]
    Prefix --> Cue
    End -->|да| Reply["Декодировать ответ и сохранить состояние ветви"]
```

`pure_neural_generate_response()` использует `_language_token_distribution()` и `_language_token_components()`. Отсутствие событий, некорректные logits, EOS и лимит длины различаются в диагностике. Запрос истории диалога имеет отдельный путь наблюдаемой памяти. Режимы подготовки запроса и дополнительные окна восстановления включаются явно.

### Жизнь, обучение и сон

```mermaid
flowchart TD
    Wake["Бодрствование"] --> Tick["IntegratedOrganism.tick: 1 мс"]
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

Генерация не запускает полный цикл сна на каждом токене. Внешнее обучение и перенос пакетов описаны в [протоколах](docs/PROTOCOLS.md); они требуют отдельной проверки нативного контура.

### Где проверять и обновлять схемы

| Граница | Источник |
|---|---|
| Подготовка, окно, выбор и остановка | [flat.py](ziwago/organism/flat.py) — `_prepare_language_query`, `_language_token_components`, `_language_token_distribution`, `pure_neural_generate_response` |
| Часы, химия, память, обратная связь | [integrated.py](ziwago/organism/integrated.py) — `tick`, `present`, `present_fast` |
| Колонки и события Mesh | [moe_cortex.py](ziwago/cortex/moe_cortex.py) — `SparselyGatedCorticalMoE.step`, `CorticalSynapticMesh.integrate` |
| Признаки и локальный кредит | [spiking_language.py](ziwago/cortex/spiking_language.py), [coincidence_sll.py](ziwago/cognition/language/coincidence_sll.py) |

При изменении маршрута, владельца состояния, условий пластичности или остановки обновляйте соответствующую схему вместе с кодом. Проверяйте фактические вызовы и флаги; результаты измерений храните в [STATUS](docs/STATUS.md).

## Архив отдельной лаборатории

[SpikingConnectome (архив)](docs/archive/connectome/README.md) сохранён отдельно. Его код, CLI, тесты, токенизаторы и исторические результаты не являются частью активного Flat и не запускаются из стандартного тестового набора. Общие низкоуровневые компоненты Flat остались на месте.
