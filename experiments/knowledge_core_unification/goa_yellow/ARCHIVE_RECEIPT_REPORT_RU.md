# GOA-YELLOW · ретроспективная проверка архивных NKB/RACR квитанций

**Итог: полная строгая квалификация `audit_stock_window` на настоящих acquired RoleWindow не воспроизводима по доступному checkout.** Частично проверена реальная историческая квитанция обычного NKB1 CB. Не восстанавливали отсутствующие данные и не создавали `StockRoleMatch`, `CoordinateLease`, `Event` или owner/page join по хешам/сводкам. Новых физических тактов 0, stock/Blue не менялись.

## Что действительно доступно

1. `experiments/knowledge_core_unification/native_knowledge_consolidation/evidence/smoke_ci.json`, SHA-256 `61fe2a36aace65c3c99030604e622b673abacb1b1d8452f8da3e3b58a245263f`, точно совпадает с опубликованным [отчётом исторического CI smoke](../native_knowledge_consolidation/REPORT_RU.md). Исторический источник `d6df94eef10b6ae964ea5e718c098051183d3dc6`, CI 53157660319. Метаданные: actual CPU Flat, 2×32, 28 тактов всего, два native training updates, одна acquired page. Содержит одно обычное окно NKB1 CB, не RACR acquired RoleWindow.
2. `experiments/knowledge_core_unification/nkb2_role_resonance/aggregate.json`, SHA-256 `a1105610cc4fab15b6bb3dc79099d398474a613a3c79c51f6aa086c8ec091de8`. В checkout только public aggregate, не исходные окна/квитанции. `aggregate.py` прямо исключает raw traces. [NKB2 coordinate report](../nkb2_coordinate/REPORT_RU.md) помечает исходные native rows приватными. В просмотренных NKB2 role/coordinate, NKB3/4/5, NKB1 evidence/Blue папках нет опубликованных raw JSON RoleWindow с `role_addressed`, а в NKB1 smoke есть полные raw fields лишь обычного Window. Не пытались получать приватные файлы или веса.
3. Проверка исходных Git blobs stock `native_knowledge_core.py`, `native_knowledge_port.py`, `native_knowledge_coordinates.py` в GY03 совпала 3/3 с `nkb2_role_resonance/SOURCE_PINS.json`. Это совместимость исходников, не подтверждение текущего владельца/сессии. Другие HMT/Wave42 архивы с иным scope не подменяют отсутствующие acquired-RACR квитанции.

## 1. Что независимо перепроверено по настоящим опубликованным raw rows

`archive_receipt_audit.py` читает только два pinned файла, проверяет SHA перед JSON, выдаёт компактный результат без raw rows. Для обычного исторического CB Window:

| Проверка доступных полей | Результат |
|---|---:|
| Непрерывные frame ticks относительно recorded start/ticks | 4/4 |
| Уникальные, хронологически и по active-zone согласованные `(tick, zone)` | 8/8 |
| Положительные dose, изменившие afferent SHA | 8/8 |
| Явно записанные page rows / source fallback rows | 4 / 4 |
| Физическая верхняя граница дозы по archived zone weight, score, энергии и preregistered max_gain=.1 | 8/8 |
| Численное равенство этой верхней границе | 8/8, max residual 1.7347×10⁻¹⁸ |

Сумма восьми зарегистрированных dose 0.08887198275608171 (не джоули). Это проверка согласованности архивных данных с верхней границей `base_norm × max_gain × min(now_energy, plan_energy) × lane_weight`. В stock CB вес page lane берётся из зарегистрированных zone/score, source fallback — из zone weight. **Actual `bank.gain(z)` не сохранён**: численное совпадение не позволяет восстанавливать его или заявлять независимую проверку полной фактической формулы. Имели только geometry SHA и lane_count, без текущего ordered RolePlan/role inventory; chronology frame/row проверена, но не выбор точного физического lane в каждом тик по отсутствующему плану. SHA спайков/Mesh не дают own local Event count. Не подменяли неизвестные числом ноль.

В доступном smoke нет `role_addressed`, `acquired` role flag, activation source/RoleWindow inventory, current HKB fact/source/version/native Page event join, authenticity of local Events. `operator_calls=3`, имеются role-interaction lanes и source fallback. Поэтому не передавали этот Window в текущий строгий role contract как будто это живой RoleWindow: проверка без настоящего match/owner/lease отказана.

## 2. Только исторически опубликованные агрегаты, не новая независимая перепроверка raw

Два acquired-role smoke (28461/28463): 124 исторических такта, 4 страницы; `role_CB` + `mixed_role_CB` суммарно 20/20 reported exact role doses (все page doses; source fallback 0), 32 dendritic rows. `aggregate.py` проверял совпадение `record/kind/zone/geometry` с recorded resonance, но эти отдельные строки отсутствуют в checkout. Составное сравнение `role_CB` vs `mixed_role_CB`: 8 paired rows, **0/8 dose-matched**. Даже historical branch/soma различия не поддерживают строго matched-dose причинное сравнение из этих восьми строк.

Source-only receiver (отдельно, не acquired memory proof): для observe, CB, role_CB, swap_role, flat_role, gram_role — **4/8 complete в каждом**. Published `native_event_rows=24` в каждом arm — число `native_eventful` decoder rows по коду producer, не число authenticated own-zone spike/Mesh `Event` receipts. Phase arm не проведён (0 попыток, не отказ 0/N). Никакого причинного выигрыша content от correct role по этим результатам.

## 3. Проверки реализации и решение

**55/55** совокупных тестов GOA native seam на GY03 `2accac3a` (49 прежних + 6 новых). Новые тесты читают настоящие pinned архивы, отклоняют 13 in-memory мутаций clock/duplicate/order/zone/dose/afferent/source/operator полей, неправильный checksum и отсутствующий live role match. Отдельная изменённая fixture с меньшей дозой остаётся в пределах cap, но не получает `exact_dose_rows`; это контроль семантики метрики, не альтернативная физическая квитанция.

Компактный `ARCHIVE_RECEIPT_DIAGNOSTIC.json` имеет `exact_role_schedule_rows=null`, `exact_dose_rows=null`, `authenticated_local_event_rows=null`, `strict_live_role_audit_exercised=false`, `current_authority=false`, `execution_permitted=false`, `new_native_ticks=0`. Для следующего настоящего эксперимента нужны локальные действительные raw acquired RoleWindow receipts, current owner/page/source/graph identity join, stock plan/activation/gain pinned before tick, actual own local Events (spikes and Mesh counts), exact same-parent/dose/clock controls. До этого archive diagnostic никак не повышает GOA до физического исполнения и не подтверждает улучшение речи.
