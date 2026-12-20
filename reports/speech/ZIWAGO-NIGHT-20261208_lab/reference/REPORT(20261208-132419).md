# SPEECH-015R — итог выполнения

**Дата:** 2026-12-08  
**Итог runner:** `PARTIAL_OR_BLOCKED`  
**Постфактум по сохранённым данным:** все четыре обучаемые ветви имеют полный endpoint; финальный статус занизил дефект предиката завершения. Повторный запуск не выполнялся.

## Краткий вывод

Исправленный mixed tolerance подтвердил настоящий credit из `SLL.learn()` на обоих seed. На каждом seed соблюдены четыре физических Mesh-тика, один decoder frame и denominator=4. Фактический credit прошёл компонентный допуск `atol=2e-7 + rtol=2e-4*abs(expected)` и глобальный relative-L2 контроль. Записи показывают вызовы настоящих `SLL.learn()` и `CorticalSynapticMesh.learn()`, ненулевые изменения Z/R в disposable контроле, отсутствие дополнительного деления на четыре и отсутствие target в forward.

Обучение выполнило 16 принятых Z-шагов для `Exact CE` и `Diagonal Legacy` на обоих seed. Endpoint checkpoint на шагах 4, 8 и 16 записаны; endpoint reset, полная eventful support и целостность замороженных параметров подтверждены. Однако предоставленный runner завершил job как `PARTIAL_OR_BLOCKED`, поскольку learned step-0 checkpoint получил статус `PASS` от baseline, тогда как `_branch_completed()` требует `CAPTURED` для **всех** шагов, включая 0. Поэтому terminal comparisons не были сформированы. Это проверено отдельной обработкой уже записанного JSONL; модель повторно не запускалась, а исходный terminal не переписывался.

По фактическим endpoint-метрикам снижение held-out NLL наблюдается у обеих обучаемых ветвей на обоих seed. Критерий приобретения достигнут только `Diagonal Legacy` на seed `20262301` (+2 правильных ответа из 16). На seed `20262300` baseline уже 16/16, поэтому acquisition там не тестируется; `Exact CE` на втором seed дал +1, ниже критерия. Воспроизводимость приобретения на двух seed **не подтверждена**.

## Запуск и безопасность

- Лаборатория: `reports/speech/SPEECH-015R_lab`; отдельные ledger и output, без повторного использования результатов S015.
- Интерпретатор: `reports/speech/.venvs/speech013r_py314/Scripts/python.exe`, Python 3.14.6; запуск с `-I -B`.
- Manifest пакета проверен; предоставленный launcher preflight завершился `PASS`.
- Preflight: 60 тестов за 17.885 с; mock orchestration `PASS`, 2 seed, все 3 arms, 2,724 JSONL-записи, native SLL→Mesh mock path; 4 тика / 1 frame / denominator 4. CUDA не импортировалась launcher-ом и была скрыта в дочернем процессе.
- Использован один разрешённый CPU model-job: `attempt_count=1`, `returncode=0`, `retry_allowed=false`, watchdog 120 с. Внешний `limited_run` завершился примерно за 37.6 с; пиковая память 1.02 ГБ при лимите 2.26 ГБ; CPU cap 40%. Никаких лимитов не повышали.
- Checkpoint не загружался, полный организм не создавался. `normalization_vjp_enabled=false`.
- SHA-256 `moe_cortex.py` до и после: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`.
- SHA-256 `spiking_language.py` до и после: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.
- Production, физиология, checkpoint и правила `Mesh.learn` не изменялись. SPEECH-016 не начинался.

## Проверка native credit

| Seed | Смешанный компонентный допуск | Global relative L2 | Максимальная абсолютная ошибка | Relative-L2 ошибка | Фактическая / эталонная норма |
| --- | --- | --- | ---: | ---: | ---: |
| 20262300 | PASS | PASS | 1.02053e-6 | 6.71135e-8 | 23.70071289 / 23.70071182 |
| 20262301 | PASS | PASS | 1.31814e-6 | 9.24943e-8 | 19.30673493 / 19.30673642 |

Обе абсолютные ошибки превышают прежний абсолютный порог; обе проходят только новый заранее разрешённый смешанный критерий. Это согласуется с точностью float32 и не используется как основание менять веса/параметры протокола. В обоих capture есть реальный `SLL.learn()` → `Mesh.learn()` вызов, 4 тика, 1 decoder frame, denominator=4. Параметр `no_extra_credit_divide_by_four=true`.

Finite-difference CE directional check также прошёл на обоих seed: ошибки `9.3908e-9` и `8.4284e-10` при допуске `1e-7`.

## Held-out endpoint — метрики

NLL decrease = baseline held-out NLL минус endpoint held-out NLL. Порог NLL screen — не менее 0.005, без потери top-1; acquisition требует не менее двух дополнительных правильных ответов при baseline headroom ≥2.

| Seed | Arm | Held-out NLL: baseline → endpoint | ΔNLL | Top-1: baseline → endpoint | Acquisition |
| --- | --- | ---: | ---: | ---: | --- |
| 20262300 | Exact CE | 0.553843 → 0.525334 | +0.028509 | 16/16 → 16/16 | Не тестируется: baseline ceiling |
| 20262300 | Diagonal Legacy | 0.553843 → 0.526750 | +0.027093 | 16/16 → 16/16 | Не тестируется: baseline ceiling |
| 20262301 | Exact CE | 0.611841 → 0.571496 | +0.040345 | 13/16 → 14/16 | Не доказано: +1, требуется ≥2 |
| 20262301 | Diagonal Legacy | 0.611841 → 0.571527 | +0.040314 | 13/16 → 15/16 | Критерий достигнут на этом seed: +2 |

Все четыре endpoint-а имеют 16/16 eventful held-out примеров, path-L2 около 0.128, 16 принятых шагов и reset-control `PASS`. `E`, `T`, `W0` и `R` сохраняются неизменными между ветвями/обновлениями; обучается только экспериментальная Z. Все held-out итоги рассчитаны из endpoint-логитов, target использовался только при scoring, не в forward или update.

## Почему terminal runner пометил полный прогон как PARTIAL

В `run_speech015.py` `_branch_completed()` (строки около 1106–1113) проверяет, что `summary.status == "CAPTURED"` для каждого шага из `(0,4,8,16)`. При подготовке baseline checkpoint для обучаемых arms около строки 1251 используется `dict(state["baseline"], ...)`, и поэтому запись шага 0 сохраняет исходный `status="PASS"`. Она при этом содержит baseline метрики и reset-control `PASS`, то есть checkpoint существует и валиден. В JSONL четыре обучаемые ветви имеют статусы checkpoint `[PASS, CAPTURED, CAPTURED, CAPTURED]`, 16/16 `ACCEPTED` batches, правильный path budget и endpoint reset `PASS`. Несовпадение строки статуса с предикатом делает `_branch_completed()` ложным для всех arms, затем runner записывает `PARTIAL_OR_NOT_RUN` в сравнения.

Для аудита создан `posthoc_speech015r_adjudication.py`: он читает только сохранённый JSONL и подтверждает completeness по данным, не импортируя Torch и не запуская модель. Результат в `output/posthoc_adjudication.json` имеет статус `DATA_COMPLETE_RUNNER_FALSE_PARTIAL`. Это отдельная постфактум-проверка; официальный ledger и terminal остаются исходными (`COMPLETED` launch / `PARTIAL_OR_BLOCKED` model terminal), чтобы не скрывать дефект harness.

## Итог и ограничения

1. Native SLL credit и численный допуск подтверждены на обоих seed.
2. Обе ветви снизили held-out NLL на обоих seed, сохранив или улучшив top-1.
3. `Diagonal Legacy` достиг порога acquisition на одном seed; двухseed-воспроизводимость не показана.
4. Формальный terminal runner остался `PARTIAL_OR_BLOCKED` из-за дефекта completion predicate на step-0 learned checkpoints. Это не сбой model-job и не отсутствие endpoint-данных.
5. Не повторять S015R автоматически и не считать этот результат основанием для production-интеграции. Ремонт completion predicate потребует отдельного разрешения, так как единственный model slot S015R использован.

## Evidence

`SPEECH-015R_evidence.zip` содержит исходный протокол и пакет, executed source snapshots/hashes, preflight/tests/mock логи, launch ledger, resource log, полный raw JSONL, постфактум adjudication и этот отчёт. Виртуальное окружение и чекпоинты исключены.
