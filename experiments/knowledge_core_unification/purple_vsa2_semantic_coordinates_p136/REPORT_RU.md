# P136 — семантическая координата вместо бесконечного разрастания предикатов

P127 сделал 8 смыслов отдельными HKB predicates. На масштабе
P134 (144 sense addresses) обнаружены два реальных предела
уже существующей схемы: **KnowledgeBody ≤128 predicates,
Memory.acquire ≤32 predicates**. Прямой подход не может
иметь один такой owner на этом наборе. Новый detached
Registry связывает внешне разрешённую sense inventory
с одним relation family, кодируя пару (базовый наблюдаемый
context, sense) в стабильный canonical typed context ID.
Scope, time, agent/patient отдельно. Логические значения
не смешаны; digest — целостность, не аутентификация.
Внешние fact packets независимо подготовлены fixture,
candidate выбирает **только** read адрес.

Строгий comparator direct: минимум два test-only HKB
owners (128+16 predicates), пять существующих Memory
shards ≤32. Это только сопоставимый эксперимент,
не предложение нового multi-owner production. Первый
setup выявил прежний limit128 до физических тиков,
оба seed повторены с этим сильным comparator.
Coordinate arm — один фактический owner, одна M/width.

**Actual Flat input-only**, seeds10511/10513, P134
stable512 source sense квалификация, 144 смысла,
2 роли, 288 source queries/seed, без target в source.
Одна независимая отсутствующая факт-запись; остальные
143 two-group HKB fields. 0 физических тиков.

На обеих схемах все 288/288×2 seed source candidates
квалифицированы; 286/286 observed +2/2 unknown на seed,
exact target+field parity в 256/512D до и после
того же обновления. Один witness revision вызывает
conflict, второй — новый внешний target/field, остальные
retained. Чужой scope/context/time не адресует смысл;
отзыв одной группы даёт insufficient. 1/1 unit test
на canonical address independence и stale schema.

| Derived M (143 slots) | Direct shards | Typed coordinate |
|---|---:|---:|
| Owners | 2 | **1** |
| M instances / width | 5 | **1** |
| pages 256 | 5 | 4 |
| payload 256, B | 10 240 | 8 192 |
| pages 512 | 5 | 2 |
| payload 512, B | 20 480 | **8 192** |
| directory ~B | 23 907 | 29 806–29 810 |

512 payload −60%, payload+directory ~−14.4%, но
на 256 сумма больше (~+11%). Batch read coordinate
медленнее в этих измерениях (например .199 vs .118 s
при seed10511/256; единичный run/generation, не устойчивый
benchmark). Преимущество именно архитектурное:
не разрастание predicate schema и один owner,
**2/2 correctness/authority gates**. Не автоматически
менять HKB schema или runtime. Для полноценной интеграции
потребуется explicit continuous Atlas context routing:
этот опыт не утверждает, что encoded context уже умеет
непрерывную геометрию, а только точный factual/M read.
