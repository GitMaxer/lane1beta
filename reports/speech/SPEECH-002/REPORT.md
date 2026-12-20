# SPEECH-002 — безопасный checkpoint smoke и tiny trainability baseline

**Дата:** 2026-12-06  
**Статус:** `PARTIAL` — A заблокирован безопасным лимитом памяти; B завершён как bounded эксперимент с диагностическими пробелами.  
**Ревизия:** `df89d8169a48a15cf4a89db3bf16c69ca9406140`.  
**Решение по этапам:** G0 остаётся открытым. G1–G8 не запускались.  
**Production diff:** нет; изменены только отчёты и диагностические файлы внутри `reports/speech/SPEECH-002/`.

## A — восстановление рабочего checkpoint

**Статус: `BLOCKED_RESOURCE`, не `BLOCKED_COMPAT`.** Полный организм и checkpoint не восстанавливались; инференс на обученных весах не запускался. Кандидат из задания SPEECH-001 — `Produce/checkpoints/ziwago_v20_candidate_1794861398273957700.pt`, размер **1,954,794,600 байт**, SHA-256 `880acb705fdfaeb437a2f370df445c96c28f8f8576dcbcde4f934bd0bf26dd8b`. Хэш из SPEECH-001 и финальный хэш совпали. Это исторический кандидат от 16 ноября 2026 года; оснований называть его лучшим или актуальным после обновлений архитектуры нет. В прошлой инвентаризации его оболочка указана как core `ziwago.checkpoint.v16.2 (core), v20_schema_version=ziwago.checkpoint.v20.0`; текущий loader в этой задаче schema validation не выполнял.

GPT-2 `vocab.json` и `merges.txt` соответствуют embedded tokenizer hash `d16567cd4d433cc4f5ae8a566e04c9d0f1959e2ca6d43706712a2dad66ba09f5` по SPEECH-001. Обучающий отчёт рядом по времени (`Produce/v20_training_progress_1794856215243847600.json`) фиксирует одну эпоху, 2,111 принятых BPE-токенов и source hashes `9630…f534` / `a597…89d7`; эти hashes не связывают отчёт с выбранным checkpoint и не подтверждают held-out provenance.

### Ресурсное решение

До попытки полного restore безопасный потолок `limited_run` составлял **2.71 ГБ** на metadata probe; финальные tiny jobs получили динамические caps **2.71 и 2.77 ГБ** и фактический пик **1.55 ГБ**. Имеющийся зафиксированный замер текущего fresh-organism constructor — **3.97 ГБ** (`docs/V2_HANDOFF.md`, §22; `ba44_current_snn_probe_final_20261119.log`). Значит, уже создание организма превышает действовавшие безопасные caps; restore добавил бы ещё не измеренную нагрузку. Полный процесс не запускался. Старый порог «10 ГБ» не использовался.

На момент подготовки отчёта системный опрос дал RAM total **17,111,343,104 байт**, available **4,873,072,640 байт**, pagefile free **35,827,335,168 байт**, свободно на C: **49,538,928,640 байт**; GPU — GTX 1660 Ti, **5004/6144 MiB** свободно. `Get-CimInstance` для Win32 memory/pagefile был запрещён средой, поэтому pagefile взят из `psutil.swap_memory()`. Наличие свободного pagefile не увеличивает Job Object RAM cap и не использовалось как основание обходить его.

Metadata-only layout probe зафиксировал 9,871 tensor paths, 7,497 уникальных storages, 2,247 storage groups с aliases и **1.939 GB** уникальных storage bytes. Это размер уникальных checkpoint storages, не измеренный peak RAM при restore. Основные записи: `w_readout` 256×50,257 (~51.5 MB); три dendritic readout матрицы 8,192×512 (~16.8 MB каждая); `token_embed` 50,257×64 (~12.9 MB); далее множество матриц 1,024×1,024 (~4.2 MB каждая). Кандидат проверен по закреплённому SHA-256 до/после; payload весов не загружался.

Маршрут allocation и ограничения разобраны в [`loader_memory_map.md`](loader_memory_map.md). Metadata probe заменяет storages заглушками, читает `data.pkl`, не читает tensor payload bytes; он запускался только на checkpoint с заранее закреплённым SHA. Это не заменяет штатную валидацию и restore.

## B — bounded Tiny Proof of Trainability

Статус: **`PARTIAL`** — оба seed-протокола выполнены в лимите, локальные обновления видны, но train-specific no-update parity недоступен через текущий публичный API. `PASS` не заявляется как языковая способность.

Данные — воспроизводимая синтетическая задача отображения cue IDs в target IDs: 12 train-пар с одинаково-инвентарными перестановками и 4 held-out композиции другой длины. Vocabulary Mesh — 17 ID (`0..15` и EOS `31`). Целевые поверхности не находятся во входном стимуле до своей позиции; retrieval, n-grams, hippo pool и recovery-window augmentation выключены только для этого diagnostic control. Архитектура, веса production и правила обучения не менялись.

Два заранее заданных seed прошли по 99 попыток (`6` leakage-control + `93` main; меньше лимита 100). Main schedule: 0/24/48/93; 31 короткая train-пара на seed; локальных update вызовов — **52** и **51**. CPU, wall time **41.25 s** и **40.91 s**, peak Job memory **1.55 GB** при caps **2.71 GB** и **2.77 GB**. CUDA была доступна, но не использовалась.

### Held-out кривая, объединённая по seed

| Main target attempts | Scored / 32 | Coverage | Unconditional top-1 | Conditional top-1 | Conditional top-5* | Conditional NLL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 / 32 | 0.250 | 0.000 | 0.000 | 0.750 | 2.8326 |
| 24 | 24 / 32 | 0.750 | 0.312 | 0.417 | 0.750 | 2.7338 |
| 48 | 0 / 32 | 0.000 | 0.000 | null (no scores) | null (no scores) | null (no scores) |
| 93 | 10 / 32 | 0.312 | 0.000 | 0.000 | 1.000 | 2.6408 |

**Note:** Conditional top-5 uses only scored content positions where the decoder supplies a rank; EOS has no top-5 ranking (`n_top5_scored` is recorded separately). The unconditional and conditional top-1 denominators include every scored token including EOS.

Full-vocabulary uniform top-1 chance is **1/17 = 0.0588**. An offline majority unigram fit only on train targets selects EOS ID 31; its accuracy is **0.333 train / 0.250 held-out**. At 24 attempts organism held-out top-1 is 0.3125 unconditional, close to that simple baseline on this tiny sample; at 93 it falls to zero. At 48 every held-out position is eventless. Conditional NLL declines on the subset with logits, but support/coverage changes sharply; it is not evidence that the final model is better. See common-support pairing in `summary.json`.

Final 93-attempt held-out: `n_attempted=32`, `n_scored=10`, coverage **0.312**, unconditional accuracy **0.000**, conditional NLL **2.6408**. The target is in the 17-token vocabulary at every scored position; no shortlist misses explain these failures.

### Free-run and causal checks

At baseline and final checkpoints, all **16** held-out greedy free-run attempts (4 prompts × 2 states × 2 seeds) emitted an empty response, selected no EOS, and stopped at `no_mesh_event`. Each final-seed generation took about 116–125 ms. The first token ledger reports zero Mesh event, zero spike count, zero L5 norm and no selected token. Adaptive dwell allocated one tick and stopped with `marginal_value_below_cost`: estimated information gain 0, ATP cost about 0.1004, negative expected net value. This identifies the last observable stop boundary; it does not prove that the dwell decision is the underlying physiological cause.

Matched same-prefix / reversed-target leakage control: target IDs are absent from stimulus; pre-update logits after exact restore match and are all-zero because no Mesh event exists. The identicality check therefore has low sensitivity. The two reversed-target arms produce different post-update fingerprints, and each seed reports target-dependent local weight changes. Evaluation rollback fingerprints match before/after. The inference wrapper matches the shared no-update primitive (`max |Δlogit|=0`), but trainer-specific parity remains unverified because `train_wave` hardwires `cortical_learning=True` and exposes no equivalent no-update switch.

Natural eventless traces are included in [`trace.json`](trace.json): raw per-zone neuron state, Mesh ledger, source diagnostics, adaptive dwell, chemistry and before/after state. `CorticalColumn.last_phase1_stats` retains per-zone means for effective threshold and `theta_eff − soma`; the captured zone samples report `spike_fraction=0` and `V_s − theta_eff≈+26.1…+26.2 mV`. The per-neuron `theta_eff` vector and refractory value immediately before spike gating are not persisted, but post-step refractory and down-phase latch are included. Mesh frame telemetry reports active zones, zero zonal spike fraction/norm, zero winning-zone count, and zero mesh winners, while the recurrent candidate remains nonzero. This is a concrete mismatch to investigate, not proof by itself of a threshold bug.

## Тесты, изменения и ограничения

- `python -m py_compile reports/speech/SPEECH-002/tiny_trainability.py reports/speech/SPEECH-002/assemble_evidence.py` прошёл.
- `pytest` в SPEECH-002 не запускался: production-код не менялся, диагностические прогоны завершились штатно. Из SPEECH-001 остаются известные F08: 30 pass / 1 failure / 1 error в `test_v19_spiking_language.py`; recovery suite 7/7. Эти тесты здесь не перезапускались и новых тестовых регрессий не заявляется.
- Не менялись production source, конфигурации, веса, learning rules, checkpoint и checkpoint loader. В отчёт добавлены только synthetic fixture, tiny diagnostic script, JSON/JSONL, трассы, логи и документация.
- Не выполнены: full checkpoint restore, ordinary `chat()`, real-language evaluation, GPU execution, validation of checkpoint-bound train/held-out provenance, full rollback/fault injection, trainer-specific update-disabled parity. Поэтому G0 и качество полезной генерации остаются открытыми.

## Следующий единственный диагностический шаг

Следующий единственный диагностический шаг — снять один и тот же no-event cortical tick без обучения с входными `refractory`, `down_phase_mask`, `s` до и после метаболического gating, `theta_eff` и `v_s` на одном и том же пуле. Код сравнения порога и создания спайка находится в [`neuron.py`](../../../ziwago/core/neuron.py#L385), метаболический latch — там же около строк 396–420, агрегаты зоны — [`column.py`](../../../ziwago/cortex/column.py#L984). Проверяемое условие: если `v_s > theta_eff`, `refractory<=0` и `down_phase_mask=False`, но итоговый `s=0`, то воспроизводится локальное несоответствие в timing/маске; если один из гейтов активен, он объясняет нулевой spike fraction. Никаких порогов в этой диагностике не менять.

Подробные команда, условия и ресурсы: [`commands.txt`](commands.txt), [`resources.log`](resources.log), [`manifest.json`](manifest.json). Архитектору передан архив [`SPEECH-002_evidence.zip`](../SPEECH-002_evidence.zip).
