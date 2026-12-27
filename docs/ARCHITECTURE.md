# Архитектура Ziwago / Lane1: активный Flat

Flat — цифровой спайковый организм с рекуррентным состоянием. Не является внешней LLM-обёрткой или архивным SpikingConnectome. Нативная физиология и события остаются единственным источником живого выхода.

## 1. Нативный контур

    Input/token → сенсорный VSA / query preparation → Cortex (routing, FF/FB/REC)
        → NeuroMesh (событийная доставка, рекуррентность)
        → Coincidence SLL (временные bins, role binding, нативная проекция)
        → raw token → следующее состояние организма

Это схема функциональных границ, не буквальная линейная последовательность: контекст, память, обратная связь, маршрутизация и химия воздействуют на последующие физические тики.

| Компонент | Путь |
|---|---|
| Живой организатор, язык, память | ziwago/organism/flat.py |
| Физическая координация тиков | ziwago/organism/integrated.py |
| Cortex, маршрутизация, NeuroMesh | ziwago/cortex/ |
| Нативный SLL и диагностика выхода | ziwago/cortex/spiking_language.py, ziwago/cognition/language/ |
| Эпизодическая и рабочая память | ziwago/memory/, ziwago/cognition/language/ |
| Физиология, химия, гомеостаз | ziwago/chemistry/, ziwago/core/, ziwago/homeostasis/ |

Физический тик — причинная единица жизни. Наличие спайков не само по себе доказывает полезное знание; активность, нулевая активность при наблюдении и отсутствие экспозиции различаются. Число предъявлений не равно тикам. Каждая зона имеет адрес и собственное состояние.

### Экспериментальная локальная химическая связь (opt-in)

    Previous volume H2S → mean local saturating occupancy → effective D-serine
      → existing zonal NMDA gain → cortical apical current → next volume update

Флаг `IntegrationConfig.volume_h2s_nmda_enabled` по умолчанию False; без объёмной химии или при её абляции связь не активна. Глобальный резервуар D-serine не переписывается. Это проверяемая модельная гипотеза, не количественная биологическая калибровка.

## 2. Внешнее обучение и приём

- Тренер работает с detached native arrays и точным snapshot, с зафиксированной идентичностью seed, состояния, словаря, topology, адресов и binding.
- F0 учит SLL на нативно наблюдаемых признаках; F1 и reduced models являются внешними исследовательскими аппроксимациями динамики до отдельной проверки. См. ziwago/cortex/trace_frozen_replay.py, trace_first_trainer.py, full_flat_trainer.py, ziwago/organism/trainer_handoff.py, native_slot_bundle.py, trace_acceptance.py.
- Не путать эквивалентность конкретного оператора с полной нативной траекторией. Только измеренная нативная генерация и независимая retention/continued learning дают основания для принятия.
- Транзакция staging на точной копии и rollback обязательны; проверка и кандидат не означают разрешение живого импорта.

## 3. История

Механизмы старого Flat по-прежнему сохранены: опциональные плотные дендритные банки, RMS-масштабирование столбцов SLL, быстрый расчёт гомеостаза, исправления допуска SWR. Подробные результаты в [STATUS](STATUS.md) и [PROTOCOLS](PROTOCOLS.md). Исторический снимок прежней документации сохранён [отдельно](archive/connectome/history/ARCHITECTURE_2026-12-25.md). Он смешивал описание двух независимых лабораторий; не использовать его в качестве текущего канона.

## 4. CAM research branch (experimental only)

`ziwago/research/` has independent references for retrieval, context, credit,
compression, response and replay. `cam_native` performs exact-anchor paired
read-only evaluation using the original trace capture and raw generation.
A process-local scope admits fixed pre-Mesh cue gains and internal CA3 read
iteration only for the exact receiver in a native evaluation transaction;
there is no persisted flag, decoder-logit addition, default policy change,
new global physical clock, or release path. Candidate weight/credit/replay
operations remain detached. See [protocol](archive/CAM_DYNAMICS_2026-12-27.md).
