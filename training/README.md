# Training — единая точка входа для тренеров Lane1

`training/` содержит канонические запускаемые тренеры и обучающие исследовательские протоколы. Импорт папки ничего не обучает. Все старые пути в корне и `tools/` сохранены как маленькие совместимые перенаправления; код обучения здесь в одном экземпляре. [Манифест перемещения от 26.12.2026](RELOCATION_MANIFEST_2026-12-26.csv) содержит каждый прежний и новый путь.

## Направления

| Папка | Назначение | Основной вход |
| --- | --- | --- |
| [`full_flat/`](full_flat/) | Внешнее батч-обучение заранее остановленного точного Flat; сокращённая динамика, переносимые кандидаты | `train_full_flat_external.py`, `full_flat_trainer.py` (API) |
| [`trace_first/`](trace_first/) | TRACE-FIRST: точный захват/предварительная проверка, F1, контролируемый F0-off/on | `train_trace_first.py`, `run_matched_f0_native_pilot.py`, `trace_first_trainer.py`, `trace_frozen_replay.py` (API) |
| [`cortex/`](cortex/) | Внешняя дистилляция проводимости отдельных зон Cortex | `external_drive_trainer.py` (API) |
| [`readout/`](readout/) | Readout/SLL, knowledge pack, изолированный кандидат и протокол слотов | `train_knowledge_pack.py`, `slot_readout_candidate.py`, `slot_reintegration_candidate.py` (упаковка/проверка) |
| [`native/`](native/) | Нативное обучение полного организма и сравнение отдельных языковых модулей | `run_ziwago_v19.py`, `run_language_module_sweep.py` |
| [`mesh/`](mesh/) | Ограниченный эксперимент BPTT/trajectory distillation на нативном разреженном Mesh | `experiment_mesh_bptt.py` |
| [`memory/`](memory/) | Ограниченный эксперимент компиляции ассоциативной памяти CA3 | `experiment_ca3_batch.py` |
| [`scalable/`](scalable/) | Потоковое локальное обучение, композиция, перенос и калибровка | `scalable_learning.py`, `scalable_composition.py`, `scalable_continuity.py`, `scalable_perspectives.py`, `scalable_rebase.py` |
| [`syntax/`](syntax/) | Внешняя тренировка ограниченной BA44 frame policy по UD EWT | `build_ba44_ud_frame_policy.py` |
| [`voice/`](voice/) | Локальные обучающие голосовые протоколы, контролируемый перенос, адаптация ролей/полей/словаря, обучение по проверенным эпизодам | `mesh_voice.py`, `voice_detail_train.py`, `voice_active.py`, `voice_lesson.py`, `voice_revision.py` и остальные fit/learn/grow workflows по манифесту |
| [`legacy/`](legacy/) | Исторические v9 GPT-2 BPE и v14 dialogue entrypoints | `train_ziwago_v9_gpt2vocab.py`, `train_ziwago_v14_pure_synaptic_dialogue.py` |

## Запуск (из checkout)

```bash
python -m training.full_flat.train_full_flat_external --help
python -m training.trace_first.train_trace_first --help
python -m training.trace_first.run_matched_f0_native_pilot --help
python -m training.readout.train_knowledge_pack --help
python -m training.native.run_ziwago_v19 --help
```

Сохранены прежние команды, включая `python tools/train_trace_first.py --help`, `python tools/train_knowledge_pack.py --help`, `python run_ziwago_v19.py --help`, а также соответствующие импорты (в том числе приватные BPE-символы, использованные старым кодом). У старых импортов и нового пути один и тот же объект модуля; состояния и классы не дублируются. Подготовка данных остаётся в корневом `data/`, выходы по явным аргументам/прежним дефолтам — `Produce/` и каталоги экспериментальных отчётов. Для тяжёлых запусков применяются ограничения из [AGENTS.md](../AGENTS.md), включая `tools/limited_run.py` на Windows.

## Граница между обучением и runtime

Реализации внешнего алгоритма с историческим API в `ziwago/cortex/` не копируются и не выносятся из защищённого хеширования исходников. `training/cortex/external_drive_trainer.py`, `training/full_flat/full_flat_trainer.py`, `training/trace_first/trace_first_trainer.py`, `training/trace_first/trace_frozen_replay.py` предоставляют те же объекты модулей, а не новую реализацию. Это сохраняет канонический `runtime_source_sha256()` из `ziwago/organism/trainer_handoff.py`, контракт нативных импортов и идентификацию экземпляра. Аналогично общие математические слои, слоты, память и протоколы интеграции остаются в библиотеке `ziwago/`: `grouped_external_cortex`, `reduced_mesh_readout`, `sll_bulk_objective`, `trace_role_geometry`, `ca3_batch`, `native_slot_bundle`, `trainer_handoff`, `trace_anchor`. Они не являются самостоятельными CLI.

Профилировщики, чистая диагностика, контрольные абляции, захват без обучения, препроцессинг датасетов, проверка кандидатов и тесты остаются в `tools/`, `tools/probes/`, `scripts/`, `tests/`. Исторический Standalone Connectome не возвращается из архива в эту структуру. Не переносите в неё данные, приватные Kaggle-скрипты/credentials, сгенерированные checkpoint/candidate/receipt или содержимое `Produce/`.

Результат тренера — не автоматически принятая модель. Состояние/seed, source hash, role-VSA, нормативные коридоры, exact rollback, retention и нативная генерация требуют отдельной проверки. См. [PROTOCOLS.md](../docs/PROTOCOLS.md), [ARCHITECTURE.md](../docs/ARCHITECTURE.md), [STATUS.md](../docs/STATUS.md).
