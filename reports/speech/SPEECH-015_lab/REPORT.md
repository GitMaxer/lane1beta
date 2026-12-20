# SPEECH-015 — итог и evidence

**Статус:** `PARTIAL / NATIVE_CREDIT_GATE_REJECTED_BY_ABSOLUTE_TOLERANCE`  
**Model-job:** один разрешённый запуск использован; повторов не было.  
**Приобретение навыка:** не измерялось — Frozen / Exact CE / Diagonal Legacy не запускались.

## Краткий вывод

Настоящий путь `SLL.learn() → CorticalSynapticMesh.learn()` был вызван по одному разу на каждом runtime seed. Временной контракт прошёл: в каждом случае Mesh выполнил четыре физических тика, SLL получил один decoder frame с ID последнего тика, а `Mesh.learn()` получил `temporal_credit_denominator=4`. На обоих seed raw credit имел форму `[1, 6]`; переданы одна зональная и одна рекуррентная eligibility-запись, одна chemistry sample на финальном тике, DA=0.5 и NMDA=1.0. Вызов Mesh реально изменил disposable zonal и recurrent веса.

Runner остановил эксперимент на `BLOCKED_NATIVE_CREDIT_PARITY`. Последующая независимая реконструкция по сохранённой трассе показывает, что расхождение не похоже на неверный сигнал или ошибку временного знаменателя: направление совпало с эталоном с cosine `>0.999999999999`, относительная L2-ошибка составила `6.71e-8` и `9.07e-8`, а ошибки logits реконструированного forward были `8.34e-9` и `3.52e-8`. Формальный gate отверг записи из-за покомпонентной абсолютной ошибки `9.73e-7` / `1.31e-6`, превышающей жёсткий предел `2e-7` при float32 live credit и float64 NumPy reference. Обе записи проходят обычный покомпонентный mixed tolerance `abs(delta) <= 2e-7 + 2e-4*abs(expected)`.

Это диагностическое post-hoc подтверждение численной согласованности, а не переопределение заранее заданного gate. Поэтому сравнительное обучение и оценка качества остаются **не выполнены**. Model-job повторно не запускался.

## Preflight и ресурсный режим

- Использован существующий изолированный Python **3.14.6**: `reports/speech/.venvs/speech013r_py314/Scripts/python.exe`, запуск с `-I -B`; среда не пересоздавалась, зависимости не обновлялись.
- Preflight: `PASS`; импортная цепочка S014/S013R и фактические API проверены без импорта Torch в preflight-процессе.
- Полный набор передслотовых тестов: **55 passed**, 0 failures / errors. Из них 10 тестов S015; остальные — проверенный S014/S013R набор.
- Mock orchestration: `PASS`, 2 724 записи; проверены оба seed, адаптеры SLL/Mesh, сериализация, временные ID, четыре тика / один decoder frame / denominator=4, eventless, zero-credit, mismatch и deadline ветви.
- До запуска: RAM 17,111,343,104 bytes; свободно 5,849,915,392 bytes; рассчитанный лимит процесса 2,339,966,156 bytes. Сохранены неизменные ограничения: RAM 55% total / 40% free, CPU 40%, minimum cap 2,000,000,000 bytes; watchdog 120 s, внутренний deadline 100 s.
- Единственный job завершился с кодом 0. `limited_run` зафиксировал пик **1.01 GB** при лимите **2.33 GB**; JSONL `job_terminal` — около **6.70 s**, launcher ledger — один завершённый слот.

## Базовые результаты до native-credit gate

Обе baseline-ветви прошли replay/reset gates и имеют полное покрытие 16/16. Эти числа описывают только фиксированный readout до вмешательства в Z.

| Seed | Train top-1 / NLL | Held-out top-1 / NLL | Примечание |
|---|---:|---:|---|
| 20262300 | 16/16 · 0.552158 | 16/16 · 0.553843 | потолок accuracy; новых правильных ответов измерить нельзя |
| 20262301 | 14/16 · 0.607522 | 13/16 · 0.611841 | headroom есть, но обучаемые ветви не запускались |

## Native credit и временной контракт

| Seed | Mesh ticks | SLL frames | denominator | SLL→Mesh calls | ΔZ norm | ΔR norm | parity gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 20262300 | 4 | 1 | 4 | 1 / 1 | 0.004033 | 0.000596 | формально заблокирован |
| 20262301 | 4 | 1 | 4 | 1 / 1 | 0.004653 | 0.000348 | формально заблокирован |

Eligibility shapes: zonal `[2,6,3]`, recurrent `[6,3]`; у каждой записи одна frame/sample, tick ID совпадает с последним из четырёх физических тиков. Фиксированная chemistry: ACh=0.5, DA phasic=0.5, NMDA=1.0, task modulation=0.65. Forward parity с pinned reference — PASS для обоих seed.

### Разбор кредитного gate

`language_zonal.validate_capture()` отклоняет, если `max_abs > 2e-7` **или** relative L2 `>2e-4`; таким образом абсолютный и относительный лимиты здесь применяются одновременно. Оригинальные ошибки исключений не содержат фактические `max_abs` и `relative_l2`, поэтому `posthoc_credit_audit.py` повторно восстановил эталон только из сохранённых данных: task-pinned E/T, train-only calibration feature rows, ridge λ=0.1 и сохранённая baseline-активность того же sample. Torch и новый model-job не использовались.

| Seed | max abs | relative L2 | cosine | mixed atol/rtol | native features / logits vs NumPy |
|---|---:|---:|---:|---|---:|
| 20262300 | 9.73e-7 | 6.71e-8 | 0.9999999999999988 | PASS | 3.78e-8 / 8.34e-9 |
| 20262301 | 1.31e-6 | 9.07e-8 | 0.9999999999999989 | PASS | 3.23e-8 / 3.52e-8 |

Норма эталона, восстановленная post-hoc, отличается от сохранённой runner-нормы на `5.65e-8` и `7.98e-9`; норма baseline-активности совпадает с записанной native activity norm точно в double представлении. Это подтверждает, что reconstructed reference использует ту же точку и калибровку. Наиболее узкое объяснение отказа — абсолютный порог ниже наблюдаемого округления float32→float64; данных для обвинения Mesh/SLL wiring нет.

## Что не было выполнено

- Ни один `arm_start_control`, обучающий шаг либо checkpoint не записан (`0` branch starts, `0` learning batches, `0` candidate checkpoints). Хотя сырой `overall_verdict.branch_progress` содержит `true` для arm, это не означает завершённое обучение: поле заранее инициализируется как `true`, а execution ветвей находится внутри `if gates_pass`. Итоговая интерпретация зафиксирована отдельно в `output/final_verdict.json`.
- Recurrent-only, zero-credit native controls не выполнялись после блокировки главного gate; их orchestration проверен только на mock backend.
- Нет результатов сравнения Frozen / Exact CE / Diagonal Legacy и нет вывода об acquisition.
- Нет оснований переносить кандидата в production.

## Сохранность и provenance

Production не изменён и checkpoint не загружался. Хеши после job совпадают с preflight:

- `ziwago/cortex/moe_cortex.py`: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`
- `ziwago/cortex/spiking_language.py`: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`

Причина для следующего решения — не новый научный этап, а разрешение архитектора по численному gate: следует ли считать контракт mixed `atol+rtol` допустимым для float32 live receiver. До такого решения новая модельная попытка не выполнялась и в рамках SPEECH-015 не планируется.

## Evidence

`output/model_job_01/cases.jsonl` — append-only сырые записи, включая оба native credit-вектора и временную телеметрию. `output/posthoc_credit_audit.json` — воспроизводимая NumPy-only реконструкция и покомпонентные ошибки. `output/preflight_latest.json`, mock/test logs, `output/launch_ledger.json`, `output/model_job_01/limited_run.log`, `output/executed_sources/` и package/manifests сохраняют исходный protocol evidence. В evidence archive не включены checkpoint и virtual environment.
