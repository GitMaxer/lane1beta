# D06 — устойчивость к потере объявленных зависимостей, не только label cut
Actual pinned Yellow GY37 6b09da99caf559c328cd14344bf2d66096653dee, 8 exact Git source blobs + pinned Ultimate core SHA256 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998. Проверены SHA1 Git blob и core pin. GY37 actual qualify_source_resilience (subset_bitset) получает реальный immutable Map и independently qualified selected finite tuple. Не меняем ни одну upstream строку. 
GY37 различает метки источников, а не физически независимые причины. Его minimum_removals — число существующих label vertices, чья гипотетическая потеря уничтожает полную инъекцию atom→distinct label. D06 вводит отдельную диагностическую единицу: **гипотетическая потеря объявленного frame/anchor domain**. Эти единицы нельзя сравнивать как физические вероятности/энергии.

## Модель
Каждая текущая eligible row имеет явную неизменяемую sidecar запись со всеми необходимыми frame/anchor domains. Потеря хотя бы одной зависимости делает row недоступной в данной симуляции (AND для prerequisites благополучия); occurrence atom→label остаётся доступным, если хотя бы одна альтернативная row этого occurrence сохранилась (OR). После потери наборов domains вычисляем возможность полного distinct-label matching. 
Ищем минимальный размер loss set, который разрушает инъекцию. Producer: детерминированный перебор по cardinality, bitmask row dependencies, augmenting-path matching (Kuhn). Независимый oracle: literal set removals и рекурсивный перебор injective assignments, отдельно raw actual observed slots из Map, source filter после проверки functional conflict, complete eligible row comparison. Также brute label deletion oracle независимо сверяет GY37 actual label minimum. 
Каждая строка sidecar привязана к owner/generation/context/scope_version; требуется точный complete eligible row inventory, без дубликатов, с frame и anchor domain, не более16 разных domains. Missing/foreign/stale/malformed/unqualified → undefined, не zero. Если фактическая fully observed allocation уже deficient и complete lineage известна, exact dependency minimum0. Если lineage неполна, даже при известном label deficit dependency остаётся undefined. Никакого infer физической независимости из sidecar, no authorization to delete source or write HKB.
Модель намеренно мала (до16 domains, exponential); точный cap включает actual GY37 work + lineage validation + producer + independent oracle. При нехватке полного независимого сравнения dependency count отсутствует; отдельно ранее квалифицированный label result может сохраняться. 

## Один и тот же actual Map, одни и те же row IDs, только разные объявленные зависимости
3 occurrences, четыре одинаковых доступных source labels на каждую, две positive rows на occurrence/label (24 actual rows), label minimum2 во всех вариантах. Exact same Map.version. 
| Declared lineage | label loss | dependency loss | конкретный минимальный cut | total work |
|---|---:|---:|---|---:|
| shared global frame | 2 | 1 | frame:global | 2507 |
| disjoint per-label frame/anchor | 2 | 2 | anchor:g0, anchor:g1 | 2539 |
| overlapping row frames/anchors | 2 | 3 | anchor:0, anchor:1, anchor:2 | 4773 |
| redundant alternate rows, distinct prerequisites | 2 | 4 | anchor:g0:0, anchor:g0:1, anchor:g1:0, anchor:g1:1 | 82027 |

Все четыре actual GY37 label work1011, остальные — локальная проверка. Independent removal oracle проверил10/10/30/698 ordered candidate loss subsets (producer совпал). Разница возникает исключительно из заданной структуры зависимостей, а не улучшения label matching. Shared показывает ложную уверенность при интерпретации distinct labels как независимых источников; overlap/redundancy показывают, что потеря целого label может быть более сильной гипотетической операцией, чем потеря одной зависимости. Не утверждаем физическую robust multiplier.

32 свежих random actual Maps seed2027010269 (2–5 atoms,2–5 labels,1–2 alternative rows, 4 frame/4 anchor domains): dependency minimum ниже label в3, равен27, выше2; 12 initially deficient exact0. Все36 qualified dependency cuts совпали с независимым literal oracle, все36 label minima — с actual GY37. Это синтетические declared domains, не статистическая оценка надёжности внешних источников.

## Отказы и границы
- В том же paired map missing row/duplicate/wrong context/stale lineage/missing anchor оставляют independently qualified label2, но dependency undefined.
- Missing actual observed atom: оба diagnostics undefined, **не** deficient zero.
- Stale Map/old query и low cap4: нет qualified label/dependency result.
- One-under exact dependency cap82026: label2 остаётся, dependency deferred без частичного minimum/cut; exact cap проверен unit test. Work never exceeds assigned budget.
- Никакой physical removal или Map.revise. Состояние Map.version проверяется неизменным. Все actual GY37 flags logical_proof/empirical_independence/deletion/write/execution false. Detached diagnostic не выдаёт production permissions.

## Назначение
GOA source-resilience operator перспективен именно как выбор, *где приобретать независимое новое наблюдение*: метки источников не должны автоматически считаться разными upstream roots. Для реальной эксплуатации сначала нужен достоверный current row→frame/anchor dependency mapping с независимой внешней квалификацией; incomplete lineage — не fail-open. При большом числе domains требуется специализированный bounded solver (set-cover/interdiction, cut-based search), данный exhaustive prototype не масштабирован. Не менять GY37 label diagnostic; сохранять отдельный семантический режим и явную модель отказов. No native/default/HKB writes.

## Reproduce
    python resilience_lab.py
    python -m unittest -v test_resilience_lab
    sha256sum -c SHA256SUMS

7/7 tests. result.json содержит actual statuses, cut, per-stage logical work. No GPU/native/physical tick claim. 
