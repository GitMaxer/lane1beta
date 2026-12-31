# M314 — ролевые microzone shards против роста размерности

Одна и та же real OEWN nested 4096D atlas (107 519 competing IDs), 3 независимых atlas seed, 72 role queries, по 24 role-degree 8–15/16–30/31+. Hash-партиции на этапе observed source write; **каждый** shard конкурирует со всем атласом, source proof подтверждает только декодированное множество. Неполное чтение одного shard отказывает весь role receipt. Compare single-role adaptive up to1024, up to4096, 2/4/8 shards each max1024. Среднее batch CPU включает создание zones и decode; logical sum successful width не persistent physical bytes.

| Arm | Exact roles /72 | Targets /2116 | High degree exact /24 | Mean s |
|---|---:|---:|---:|---:|
| Split to1024 |45|688|0|1.135|
| Split to4096 |69|1757|21|2.146|
| Shard2 |59|1154|11|1.511|
| Shard4 |67|1571|19|2.256|
| Shard8 |72|2116|24|3.645|

**8 shards** вернули все 2 116 actual edges, включая 3 случая, где даже single4096 не квалифицировал весь role. Цена: общее logical success width ~159232 vs99584 у split4096, медленнее; поэтому sharding — кандидат для редкого high-load fallback, не default всех ролей. При отзыве реального target в трёх high-degree roles (degree133/133/93): 3/3 stale refused,3/3 updated exact, 21/21 неизменённых shard witness bit-exact. Unit aggregate/forgery/selective revoke pass. M316 интегрирует lazy optional shard fallback в typed relation composition при max1024. [OEWN](https://en-word.net/downloads).
