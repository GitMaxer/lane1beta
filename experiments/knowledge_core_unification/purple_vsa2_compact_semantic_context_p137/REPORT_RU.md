# P137 — компактная и стабильная координата смысла в одной HKB

P136 отвязал смысл от бесконечного predicate inventory,
но 68-символьный хеш semantic-context увеличивал directory.
Теперь явная immutable Registry отдельно хранит base
contexts и sense identities, назначает короткие стабильные
append-only ID. Canonical length-delimited namespace,
числовые IDs в key, никаких усечённых SHA и вероятностной
коллизии адреса. Старый semantic ID не переиспользуется,
retired/unknown не читаются. Добавление новой схемы
с CAS оставляет все прежние строки адресов точными.
Это schema/routing registry, не новая таблица фактических
значений, retirement маршрута не удаляет HKB факт.

Два свежих Flat seed10517/10519, фактические P136
576/576 source candidates (144 senses×2 roles×2 seed),
143 внешне наблюдаемых fact slots/seed, 2 unknown source
reads/seed. 0 физических тиков. Оба width256/512,
две независимые comparator research HKB (в каждой один
owner/family/Memory), exact target и recovered field,
all other facts retained при двухисточниковой ревизии.
Оригинальный source не содержит target. Отдельно
1/1 actual HKB unit test scope/time/context/sense
изоляции, append/retired, checksum/CAS.

| Derived M (143 slots) | P136 full hash | Compact |
|---|---:|---:|
| Directory 256, B | 29 804 | **23 070** |
| Directory 512, B | 29 800 | **23 066** |
| Payload 256/512, B | 8 192 | 8 192 |
| Owner initial canonical snapshot, B | 144 251 | **130 783** |
| Key пример, characters | 68 | **20** |

Directory −22.6% при неизменных страницах и payload
(256 4/512 2 pages), отдельно schema snapshot 2 217 B,
даже с ним net derived directory меньше на 4 517 B.
Raw owner JSON −13 468B. Median 3 batch reads/seed/gen:
в одних случаях compact быстрее, в других медленнее;
нет заявленного устойчивого latency выигрыша.
**2/2 correctness+memory gates**. Предпочтителен
compact schema в detached интеграции при явном
пределе namespace ≤32 ASCII и сохранении registry,
не вводить незаметный контекстный alias. Continuous
Atlas geometry routing с таким encoded context ещё не
проверен; runtime/default не менялись.
