# Native PreparedSession: независимая репликация 13853 и итог двух владельцев

**Квалификация: положительный механический результат на обоих независимых owner.** Межтиковое повторное использование unweighted page feature@memory при изменяющемся ZAP сохраняет полное нативное вычисление и уменьшает цену reader. Это opt-in pure read-side путь для строго закреплённого h/поколения/владельца/epoch, не универсальная оптимизация физического цикла или новый обучающий механизм.

## Независимый протокол

После зафиксированного seed 13843 проспективно выбран единственный независимый seed 13853, тот же fixed hybrid compact A3, те же бюджет, 3×18 уроков, 12 заранее сформированных случаев (3 fit rephrase + 9 novel variations), без подстройки по результатам 13843. HMT14 exact overlay (`flat=7d4d69a8e5e44d7882ed2fc177b017af73b5f449`, `integrated=644ca0a5cdceb30d2744518e03688272de9d9a60`), CPU1. Новое обучение 756 тиков, без кеша. Один свежий локальный checkpoint 155 544 605 байт, полный logical tree после записи и фактического восстановления ТОЧНО тот же snapshot:

- learned owner `f5b035f38a2cd3d54d3ee617a2553e24d1025780a712bc02dc1a99cb23de62dd`;
- checkpoint SHA256 `c8764df9d1aedb1edca43804bf8bb7dec9c1792e164bda3e6fcd862d84679872`.

Checkpoint не опубликован. В обоих seed reader-only `PreparedSession` имеет 96B cap полезного payload, физические классы и генерация не меняются, все scores и токены вычисляются заново. Порядок парных рук чередуется, scope кеша заканчивается при откате/на конце запроса. Reference — тот же exact PreparedResonator без кеша. Отказ A3 13801 и диагностика 13811 не включены в эти два успешных сравнения.

## Результат по двум независимым seed

| Показатель | 13843 | 13853 | Вместе |
|---|---:|---:|---:|
| Actual training ticks | 756 | 756 | 1512 |
| Actual paired eval ticks | 354 | 352 | 706 |
| Exact paired native cases | 12/12 | 12/12 | 24/24 |
| Exact full-vocabulary score rows (50 257 tokens) | 36/36 | 36/36 | 72/72 |
| Exact physical frames incl router, spikes, Mesh, chemistry | 144/144 | 144/144 | 288/288 |
| Exact full-owner rollback | 24/24 | 24/24 | 48/48 |
| Bridge reads | 33 | 33 | 66 |
| Real page hits / misses / fallback refusal | 26/13/0 | 24/12/0 | 50/25/0 |
| Peak unweighted payload bytes | 48 | 48 | 48 |
| Changed g, adjacent observed reads | 24/24 | 24/24 | 48/48 |
| Changed selected-page masks | 0/24 | 0/24 | 0/48 |
| Natural EOS, both arms | 12/12 | 12/12 | 24/24 |
| Completed correct, both arms | 7/12 | 4/12 | 11/24 |
| Novel correct, both arms | 5/9 | 3/9 | 8/18 |

Побитовое совпадение исходных scores проверено до дедупликации второго полного массива. Совпали также raw EOS decisions, resonance, CA3, итоговый transport, actual physical ticks. 11 запросов в каждом seed имели реальные bridge calls; один запрос на seed bridge не выбирал. Суммарно 2218 новых подтверждённых физических тиков (1512+706). Это не повторное использование ранее подсчитанных detached receipts.

## Цена операции (фактический ledger и измеренный isolated reader)

| Показатель | 13843 reference→cache | 13853 reference→cache | Вместе |
|---|---:|---:|---:|
| Products | 159744→53248 | 147456→49152 | 307200→102400 (−66,7%) |
| Memory MAC | 39456→34464 | 39456→34848 | 78912→69312 (−12,2%) |
| Fold additions | 2457→819 | 2268→756 | 4725→1575 (−66,7%) |
| Reader+lifecycle mean µs/read | 796,81→693,41 (−13,0%) | 717,92→616,76 (−14,1%) | 757,36→655,08 (−13,5%) |
| Query pair reader faster | 11/12 | 12/12 | 23/24 |
| Mean reader+lifecycle µs/query | 2390,42→2080,23 | 2153,76→1850,27 | 2272,09→1965,25 |
| Paired median saving µs/query | 367,09 | 278,81 | — |
| Measured total physical time ms (descriptive) | 1789,39→1693,39 | 1657,10→1670,60 | — |

Второй seed **не** ускорил измеренную физическую часть; суммарные physical durations подвержены вариабельности. Не заявляется ускорение всего организма, снижение энергии или пропуск физических тактов. Реальный выигрыш изолированного reader измерен с созданием/закрытием session, не включает одноразовую регистрацию замороженной модели (отдельный ledger), не является оценкой полной Python-памяти; cap относится к payload. Результат реплицирован при фактической смене g, но обе маски стабильны внутри запроса. Смена h, произвольная маршрутизация страниц, beam search, изменившаяся M или training-time пластичность не квалифицированы этим экспериментом. Detached тесты отдельно исследовали такие варианты и отказы.

## Репродуцируемость

`native_query_session_fresh.py --seed 13853 --assets ... --checkpoint <new-local-path>` (one-shot, отказывается при существующем receipt/checkpoint), `native_query_session.py`; `native_query_session_evidence_13853_index.json` и соответствующие `header` + 12 case-segments + summary. Все части ≤600KiB. `split_native_query_evidence.py verify <index.json>` независимо пересобирает и проверяет canonical logical SHA и SHA каждого файла; `--original <local-full-XZ>` дополнительно сверяет исходный архив. Оригинальные monolith XZ и checkpoint локальные, хеши сохранены. Для 13843 см. `NATIVE_QUERY_SESSION_13843_REPORT.md`; для отрицательного 13801 — `NATIVE_QUERY_SESSION_REPORT.md`; для локализации полной идентичности — `RUNTIME_PIN_DIAGNOSTIC_REPORT.md`.

**Рекомендация:** optional frozen-owner native reader path пригоден для дальнейшего инженерного review. Сохранять policy fail closed, новое поколение после изменения памяти, проверять exact source h, аннулировать на unknown rollback, не внедрять как безусловный глобальный кеш. Не переносить в main автоматически.
