# SPEECH-018R — итоговый отчёт

**Итоговый статус:** `RUNTIME_EXPERIMENT_COMPLETE / SCIENTIFIC_PARTIAL / ACQUISITION_NOT_DEMONSTRATED`.

Официальный preflight прошёл. Единственный разрешённый защищённый CPU model-job завершился штатно. Независимый rescore проверил raw JSONL и сохранённые массивы, но подтвердил выполнение только для одного из двух seed. Повторять job нельзя: глобальный one-shot marker создан, ledger фиксирует `attempt_count=1` и `retry_allowed=false`.

## Неизменные условия и протокол

- Использовано существующее окружение SPEECH-013R: Python 3.14.6 с `-I -B`; preflight и независимый rescore не импортировали Torch. В model child Torch импортирован штатно, CUDA не инициализировалась.
- Runtime plan SHA-256: `53a94de0137631a75df56237c91c1982a28e3edc1a5770ffc3ed684de58cc018`; seed `20262900`, `20262901`; alpha `0.15`, rho `0.7`. План и научные критерии не редактировались.
- Официальный preflight: `PASS`; 140/140 тестов; полный paired mock на обоих seed; package/source pins, API, общая pre-Torch цепочка и protected command validation — `PASS`. Protected command validation сообщил `model_started=false`, `torch_imported=false`; model jobs used `0` до запуска.
- Preflight resource gate после всех проверок: доступно `6,701,596,672` байт; расчётный cap `2,680,638,668` байт при cap 55% total / 40% available; CPU 40%. Требуемый минимум 2,000,000,000 байт соблюдён.
- Единственный model-job: `COMPLETED`, return code 0, watchdog 120 с / internal deadline 100 с. Ledger: 1 попытка, повтор запрещён. Лимитер установил RAM cap `2.69 ГБ`, CPU cap 40% (6 из 16 логических ядер); фактический пик памяти `1.08 ГБ`, runtime около 31 с по ledger (`23.94 с` внутреннее время runner).
- Checkpoint не загружался, production не изменён, normalization VJP выключен, `SPEECH-019` не запускался. SHA после запуска: `moe_cortex.py` — `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`; `spiking_language.py` — `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.

## Полнота данных и причинный блок seed 20262901

- Raw JSONL: 2,444 записи, SHA-256 `a4c5ef6a1cbd62a6268e5b589a00fdd25df3fa4f7d137267306ecfd8423a3500`; из них 2,208 forward trials. Rescore проверил 2,330 уникальных replay ID, 7,784 уникальных tick ID, 128 native training-credit captures, 32 принятых Z-снимка и реконструировал 136 credit vectors.
- Seed `20262900`: baseline и обе обучаемые ветви завершены. Native Credit и Exact CE каждая прошли 16/16 мини-пакетов и 16 принятых обновлений; path-L2 одинаков в пределах float32 (`0.128000024` и `0.128000028`).
- Seed `20262901`: baseline и контроли записаны, но обе обучаемые ветви не стартовали; `seed_terminal=BLOCKED_CAUSAL_GATE`, 0 принятых обучающих шагов. Четыре из четырёх native gate labels собраны. Exact-CE finite-difference gate прошёл для labels 2 и 3 и не прошёл для labels 0 и 1: ошибки `0.001068714` и `0.001575726` превысили заданный допуск `0.001`. При этом `actual_vs_oracle_analytic_error` составлял около `9.1e-9`, а `branch_stable=true` для всех четырёх проверок. Причина неполноты — именно заданный causal gate; его допуск не менялся и post-hoc не ослаблялся.
- Terminal counters: 138 вызовов SLL.learn, 136 вызовов Mesh.learn, 128 training-credit captures, 8 native-gate captures; runtime terminal `PARTIAL`. Обе ветви seed 20262901 имеют `accepted_steps=0`.

## Качество, acquisition и резервное удержание

Все итоговые значения ниже относятся к seed `20262900`, n=64 на split. NLL gain вычислен как frozen baseline NLL минус NLL после 16 шагов. Per-bit — доля правильных предсказаний каждого из двух битов. Во всех перечисленных четырёхклассовых группах `all_four_correct=0`.

| Ветка | Held-out top-1 | Held-out NLL (gain) | Held-out bit accuracy | Reserved top-1 | Reserved NLL (gain) | Reserved bit accuracy | Reserve retention |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen baseline | 19/64 (29.69%) | 1.380512 | 56.25%, 50.00% | 19/64 (29.69%) | 1.379569 | 57.81%, 50.00% | baseline |
| Native Credit, step 16 | 19/64 (29.69%) | 1.379583 (`+0.000928`) | 53.13%, 54.69% | 17/64 (26.56%) | 1.378469 (`+0.001101`) | 53.13%, 53.13% | **FAIL** |
| Exact CE, step 16 | 18/64 (28.13%) | 1.379496 (`+0.001015`) | 54.69%, 50.00% | 21/64 (32.81%) | 1.378411 (`+0.001158`) | 57.81%, 56.25% | **FAIL** |

Критерии из протокола не пройдены: quality требует held-out NLL gain `>=0.005` и ноль потерянных baseline-correct примеров. Native получил 4 новых / 4 потерянных held-out ответа; Exact CE — 3 новых / 4 потерянных. Acquisition дополнительно требует не менее 8 новых правильных ответов и reserve retention; ни одна ветвь этого не достигла. Reserve retention требует NLL gain `>=0` и `lost=0`: Native имел 3 новых / 5 потерянных ответов, Exact CE — 5 новых / 3 потерянных. Даже при net `+2` у Exact CE на reserve условие строгого удержания нарушено.

Seed `20262901` baseline зафиксирован (held-out 30/64, NLL 1.340320; reserved 29/64, NLL 1.324681), но без обучаемых конечных точек; сравнение качества этого seed не определено. Следовательно, качество на обоих seed и replicated acquisition — `false`, а не «почти подтверждено».

## Интерференция и readout refit

Четыре isolation controls прошли без нулевых пар. Отношение `isolated / matched-joint mean distance`:

| Seed | Zone 0 | Zone 1 |
|---|---:|---:|
| 20262900 | 1.3884 | 1.5011 |
| 20262901 | 1.1638 | 1.8594 |

Это подтверждает эффект предусмотренных парных вмешательств в данной задаче, но не является глобальным доказательством ёмкости или отсутствия межзональной конкуренции.

Train-only descriptive W-refit seed `20262900` выполнен для обеих ветвей и не является обучаемой ветвью эксперимента. Для Native held-out/reserved: 18/64, NLL 1.377710 / 19/64, NLL 1.376382. Для Exact CE: 18/64, NLL 1.377739 / 20/64, NLL 1.376377. Это снижает NLL относительно исходного frozen readout, но top-1 held-out не вырос. Logit parity refit прошёл: max absolute error `1.49e-8` и `7.45e-9` при допуске `1e-6`. Refitting показывает описательную линейную separability, но не доказывает acquisition в установленном readout.

## Вывод и следующий допустимый шаг

SPEECH-018R научно завершён только частично: Native Credit и Exact CE не продемонстрировали acquisition на полном двухseed протоколе, а единственный полностью прошедший seed не достиг критериев качества или reserve retention. Незначительное улучшение NLL около `0.001` не компенсирует отсутствие улучшения held-out top-1 и регрессии отдельных ответов. Одновременно второй seed корректно остановлен из-за превышения causal finite-difference допуска; запускать его повторно запрещает уже израсходованный one-shot слот.

Не менять допуск, план, seed или полученные данные задним числом. Следующее исследование требует отдельного задания архитектора. До него сохранить текущие JSONL, NPZ, ledger и глобальный marker неизменными.