# P140 — разные qualified source aliases, один смысловой адрес знания

Соединили три предыдущих механизма: P139
domain-scoped lexical alias (не глобальная equivalence),
P137 compact stable semantic coordinate и P127
read-only HKB 256/512 M. Новый surface после отдельного
приобретения не записывает факт, не дублирует память,
не меняет исходный numerical sense M. Same semantic
sense, observed location, actor и scope выбирают
**тот же точный HKB key**, независимо от фактического
лексического BPE и активной/пассивной роли. Target
отсутствует в исходном source. Scope/location,
receipt, semantic registry, identity и source pins
проверяются каждый read; нет execution permission.

Два свежих Flat CPU seed10531/10537. 8 смыслов ×
3 scopes ×2 roles ×2 surface forms, 96 queries/seed.
Независимые external facts: 23 cells из24, 2 группы
на cell. Реальные HKB M256/512 поля совпадают с
factual reader до 1e−8; 0 физических тиков.

| Проверка | 2 seed |
|---|---:|
| Canonical/alias совпадают HKB key и exact factual frame | **96/96 пар** |
| Наблюдаемый target/field | **184/184** |
| Оба surface при отсутствующем факте | 8/8 unknown |
| New alias до независимого pair evidence | 96/96 refused |
| Canonical protected при приобретении alias | 96/96 |
| Wrong-domain alias при существующем другом факте | 96/96 refused |
| Новый внешний факт, оба surface/roles | 8/8 corrected |
| Остальные запросы | 184/184 protected |
| Отзыв factual witness, canonical+alias | 4/4 insufficient |

Отзыв отдельного alias свидетеля выключает только
alias, оставляя исходный canonical read и **битовый
HKB owner/M digest**. Retirement semantic schema
ID выключает обе source навигации, но не удаляет факт.
Старые reader/registry отказываются при stale pin.
Добавление новых source/alias знаний не меняет
физическое хранилище фактов. Оба seed повторены с
точными actual source geometry pins; прежние численные
результаты идентичны, source vectors различны по seed.
**2/2 gates**. Это интеграция detached source-to-fact
read, не доказательство открытого понимания языка
или непрерывного Atlas маршрута, без runtime/default.
