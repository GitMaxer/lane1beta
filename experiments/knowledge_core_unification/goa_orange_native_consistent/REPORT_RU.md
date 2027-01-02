# N8 — штатное consistent обучение устраняет address collision, но не восстанавливает речь

**Результат:** на всех трёх новых независимых парах владельцев уже существующее публичное `query_preparation_mode='consistent'` передаёт различные source-only cues в штатный writer, допускает рекрутирование отдельных CA3 полюсов и устраняет observed cross-source ambiguous traces. При этом ни один владелец не получает квалифицированного правильного свободного ответа. **Не включать режим по умолчанию:** вместо смешения появился рост числа повторных полюсов, а после B в обоих режимах общий физический барьер события.

## Exact stock API и эксперимент

Публичный текущий `train_wave_with_neuromodulator_reward(..., query_preparation_mode=...)` принимает `native` и `consistent`; используется непосредственно, с неизменёнными `spiking,dendritic,hippocampus` и recovery=0. Free evaluation — та же публично поддерживаемая логика query mode внутри существующего native synthesis пути предыдущих протоколов, без targets, нового decoder fit, source/HKB/GOA, внешней карты, threshold или forced token. Consistent — штатный V6/V7 ordered residual от последовательности исходных токенов, без калибровки/target lookup. Нативный runtime не изменялся.

Точный pin `66a5ea80bb6f4e7f0225464f8af1554825a9c367`, 30 проверенных исходных файлов (27 текущих, отдельно канонические N4/N6/N7 диагностические протоколы). Первая проверка обнаружила устаревший import-only `role_screen.py`; две незавершённые попытки были прерваны до любого сохранённого результата, файл обновлён к точному pin и все шесть primary arms запущены заново. Их частичные тики не измерены/не включены в итог; никакого выбора по выходу.

Три заранее определённых seed 13411/13413/13417, 3/3 точные initial W пары и три независимых W. Tiny HMT14 fixture (2×32, 9 полностью зарегистрированных токенов, не настоящий полный GPT2). 60 прежних обычных A→B уроков, 300 одинаковых фактических обучающих тиков на режим (100 на владельца), 60 teacher-позиций на режим, одинаковое число dendritic updates 60. Точная read-only rollback state/W/RNG/pole bank. 108 primary free probes +18 фиксированных cross-mode seen diagnostics; held не участвовал в обучении или выборе. 186/186 пассивных cleanup сверок, 60/60 фактических native imprint routes. Полные физические тики primary опыта 1,552 (native 778, consistent 774), matched train budget и exposure, не утверждаем точное совпадение всех eval ticks.

## Что произошло с CA3

| Показатель (3 owner в режиме) | Native | Consistent |
|---|---:|---:|
| Полюсов после первых 2 уроков | 3 (все ambiguous) | 6 (все unique) |
| После A6 | 3 (все ambiguous) | 15 (все unique) |
| После B10 | 3 (все ambiguous) | 27 (все unique) |
| Реальные writer routes birth/append/merge | 3/0/27 | 3/24/3 |
| Actual normalized preparatory cue = memory imprint | 30/30 | 30/30 |
| Actual normalized cleaned old pole = memory imprint | 30/30 | 0/30 |
| Полюсов с несколькими исходными source IDs | 3 | 0 |
| Исходных owner×source с несколькими pole IDs | 0 (из-за общей коллизии) | 12/12 |

После второго урока consistent writer получает новый chosen input, dot ниже штатного merge=.985 (первый пример .73362756) и рекрутирует второй pole; все три владельца 2/2 уникальных trace IDs без конфликта. Это реально наблюдаемый эффект обычного native memory writer, а не только detached вектор. После B каждый consistent owner имеет 9 полюсов для 4 исходных источников (по 2–3 на исходный prompt): repeated residual сочетает пришедший cue с уже сдвинутым полюсом, возникает **фрагментация**. Логический объём только CA3 pole rows (64D+2048D SDR+salience по float32) 25,356 B →228,204 B по 3 владельцам, 9×, без учёта trace/metadata/owner overhead. Не утверждаем весь RSS/энергию. Нельзя считать 27 уникальных traces 27 новыми фактами: исходных owner×source 12, остальные — повторные адреса одной истории.

## Где осталась нерешённая граница

| Primary free task | Native correct / n | Consistent correct / n | Физический outcome |
|---|---:|---:|---|
| Cold A4 | 0/12 | 0/12 | 12/12 eventful в обоих, неверные непустые последовательности |
| Fit2 seen A2 | 0/6 | 0/6 | 6/6 no_mesh_event в обоих |
| After A6 | 0/12 | 0/12 | 12/12 eventful, пустой learned EOS в обоих |
| After B10 | 0/24 | 0/24 | 24/24 no_mesh_event в обоих |

- После A consistent восстанавливает **12/12** различимых actual cleaned cues, prep/query, предъявленных входов, decoder features и всех score SHA в парах с противоположными целями; **10/12** различимых реальных physical frame SHA. Native 0/12 на всех этих уровнях. Значит, источник, CA3, реальная физика и признаки действительно могут перестать быть константой. Но EOS выигрывает в каждом запросе, правильного непустого содержания нет.
- После B consistent сохраняет различимый prep/query/presented для 48/48 противоположных пар (cleaned cue 42/48), но features/scores/frames совпадают 48/48 при отсутствии событий, как в native. Учебные eventful-позиции 26/60 vs28/60, actual updates 26 vs28. Таким образом, исправление retrieval/recruitment feedback не исправляет событийный или ONSET/EOS барьер. Это не доказательство конкретной причины позднего спада.
- Допуск N6: 0/6 owner, ни двух различных правильных актуальных свободных ответов, ни квалифицированной старой положительной ретенции; **GOA/HKB exposure=0**. Held ни разу не превращался в известную целую запись. Сильнейший вывод — геометрическая различимость стала физически полезной на промежуточном уровне, но недостаточной для генеративной цели.

## Решение для интеграции

Сохранить как проверенный отрицательный/механистический результат. Не набирать больше полюсов для «улучшения» accuracy, не изменять W или пороги ради результата. Дальше независимо исследовать отсутствие final zonal MESH-events и ONSET против EOS на неизменённом stock с фактическими local physical receipts. Отдельно перспективна стабильная source-qualified память, отделяющая sensory geometry для recruitment от retrieved result, но в этой ветке никакого native runtime rewrite или нового обучения decoder. GOA не должен компенсировать отсутствие необходимого stock базиса.

Воспроизведение: `python -m experiments.knowledge_core_unification.goa_orange_native_consistent.study --seed SEED --mode MODE`, затем `python -m experiments.knowledge_core_unification.goa_orange_native_consistent.aggregate 134*.json`. Полные фактические данные `RESULTS.json.gz`, summary `SUMMARY.json`, `SOURCE_PINS.json`. CPU Torch 2.8.0, single thread per owner.
Контрактные регрессии N1/N2/N4/N5/N6/N7/N8: 35/35 pytest.
