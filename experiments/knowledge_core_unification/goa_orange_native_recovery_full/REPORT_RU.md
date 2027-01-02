# N10 — штатное bounded recovery иногда восстанавливает полный естественный ответ, но не стабильное различительное знание

**Итог:** важный позитивный промежуточный результат — на новом заранее фиксированном lesson5 в 6/24 запросах официальный cap2 восстановил действительно правильное непустое содержание **и** естественный EOS (cap0 =0/24), из них 3 held комбинации. Но в каждом отдельном владельце корректна лишь одна метка, все положительные ответы теряются далее. 0/12 owner×cap строгих admission; никаких GOA вмешательств или вывода о непрерывном навыке.

## Exact public native generation

Точный pin `345a09b17f950e031c38759ac679c024fdc0291d`, 39 проверенных исходных файлов (отдельно прежние N4/N6/N7/N8/N9 протоколы, 1 audit-only test). Отдельная техническая cold проверка seed13601 удостоверила действительный public generator route и rollback (6 тиков, не входит в prospective метрики). Три полностью новых seed 13611/13613/13617, 6 владельцев и 3 независимых W, initial W 3/3 точны внутри пар. Tiny 2×32, 9 полностью зарегистрированных токенов, не полный GPT2 или языковая переформулировка. 60 прежних обычных A→B уроков, 600 одинаковых train ticks, 120 teacher positions, 49/120 eventful. `native` и `consistent` фиксированы; ни одной адаптации после held. Все 336 public complete free generations на cold0/A5/A6/B7/B10, исходные 4 A / 8 A+B (disjoint held combos), cap0/cap2. `pure_neural_generate_response` в штатном одном луче, без ngrams, с max3, `release_adaptation=False` и без online imprint. Официальное независимое `_observe_raw_eos`+`_validate_observed_rollout` проверяет фактические recovery frames, raw provisional decisions, actual committed IDs, возвращённые surface IDs/декодированный текст, итоговый EOS. N4 строгий positive-margin+events gate согласуется с official completion во всех полных положительных случаях. 336/336 native surface verified, 6,448 точных физ. source join rows, 489 actual SLL token gates, 168/168 exact physical prefix paired cap0/cap2. Точный rollback W/state/RNG/CA3 source bank.

| Fixed checkpoint | Native cap0 / cap2 correct | Consistent cap0 / cap2 correct | Реальные события и ограничения |
|---|---:|---:|---|
| Cold0 (12 запросов на cap/режим) | 2/12 / 2/12 | 2/12 / 2/12 | исходная случайная константа одного класса на seed13617, не обучение |
| A5 (12) | 0/12 / 4/12 | 0/12 / 2/12 | cap0 полностью eventless, cap2 24/24 real onset recovered |
| A6 (12) | 0/12 / 0/12 | 0/12 / 0/12 | событие 24/24 на каждый cap, но пустой EOS/повтор |
| B7 (24) | 0/24 / 0/24 | 3/24 / 3/24 | native cap2 ещё 8 restored onsets, без содержания; consistent один правильный класс |
| B10 (24) | 0/24 / 0/24 | 0/24 / 0/24 | 96/96 всех запросов eventless даже с cap2 |

3,824 prospective физических тика (native1,772, consistent2,052; matched train 300+300). Declared actual дополнительная recovery стоимость 596 тиков, полная разница cap0/cap2 eval 704 тика из-за продолженной генерации; 32 новых onset events, не все дают правильное содержимое. Не выдавать за одинаковый latency/energy бюджет.

## Реальные полные ответы после восстановления: чего достигли и чего нет

- **Native13613 A5 cap2:** `ace` seen и `ade` held → `[7]` и действительный learned EOS `[7,8]` decoder decisions. Первое окно 4 тика без зонального события, +4 реальные recovery ticks, фактические final cells 4+4; EOS после следующего 4-tick окна eventful. 14 тиков (2 prep+12 token), полные raw target margin +.02638037, EOS +.00554483. Оба score SHA одинаковы. Это один класс, не различение.
- **Native13617 A5 cap2:** `ace`,`ade` → `[6]` + действительный EOS; +4 recovery, 14 тиков, raw margins +.05118996 и +.06084915. Те же правильные метки для обоих, одинаковые score SHA; другой случайно назначенный класс относительно 13613 не является discriminative skill внутри одного организма.
- **Consistent13617 A5 cap2:** `ace`,`ade` → `[6]` + действительный EOS, margins +.00969 на content и +.02869/+ .03605 на EOS, различающиеся реальные score hashes. Оба всё ещё одного target класса. A5 class6 не удержан ни на A6, B7, terminal10.
- **Consistent13617 B7, cap0 и cap2 оба:** `bde`,`bce`,`bdf` → `[7]` + действительный EOS (две held комбинации), margins content +.0808…+.1047, EOS +.1178…+.1334. Полные score SHA различны, но одна правильная класс-метка и предыдущий правильный класс6 утрачен. У остальных владельцев на B7 нет complete correct. Эти три ответа тоже исчезают после B10.

После полного A6 ни одного правильного полного ответа. В `consistent` правильный первый токен отдельно наблюдается: после A5 cap2 6 onset-target, из них 2 complete, 3 повторяют target вместо EOS и 1 иной continuation; A6 по 2 first-target на cap повторяют target вместо EOS; B7 по 6 first-target на cap дают 3 complete, 2 `[target]` с eventless continuation (не earned EOS), 1 повтор. Это независимый барьер содержания/остановки, не исправляется одним восстановлением onset и не подменяется правилом завершения. У native A5 cap2 все 4 target-first действительно complete, но не стабильны.

## Решение

Фиксированный N6 admission (две различные correct+EOS метки на A6, полная retention всех старых положительных и ≥2 terminal held targets) **0/12** owner×cap. Ни на одном отдельно измеренном A5/B7 owner×cap нет двух simultaneous разных правильных меток; никакой post-hoc checkpoint promotion. После B10 0 retained из всех промежуточных положительных, и нет положительных A6, чтобы измерить полноценный старый навык. Нельзя считать холодные случайные правильные одно-классовые ответы приобретением или считать отсутствие новых ответов безопасной retention. Recovery — корректный нативный механизм временной доступности event и иногда полного короткого ответа, не универсальная семантическая инновация. **Не запускать GOA source-only experiment** без независимого discriminative stock basis. Никаких изменений runtime/HKB/decoder/ASAP/threshold/state.

Воспроизведение: `python -m experiments.knowledge_core_unification.goa_orange_native_recovery_full.study --seed SEED --mode MODE`, далее `python -m experiments.knowledge_core_unification.goa_orange_native_recovery_full.aggregate 136*.json`. Полные per-owner `RESULT_*.json.gz` хранят официальные независимые receipts, scores, actual surface, final source masks и SHA точной физической траектории; `SUMMARY.json` содержит по-checkpoint и owner outcome. CPU Torch 2.8.0, single thread.
Контрактные регрессии N1/N2/N4/N5/N6/N7/N8/N9/N10: 39/39 pytest.
