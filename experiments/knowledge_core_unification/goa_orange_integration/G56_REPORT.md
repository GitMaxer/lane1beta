# G56 — exact shared current role-frame batch

All explicit per-query role plans are validated before any source read;
aggregate raw and declared packet bytes capped, canonical inventory 4,096,
logical entries 16,384. Share only exact actual canonical frames from
the same caller-serialized HKB owner. Each query reprocesses its own
typed expected identity, block, metric, logical budget and proof. Wrong
identity in one plan only refuses that plan; subsequent calls re-read
and observe source revisions. No user-injected cache, no persistent
source lease. Per-query logical result is bitwise identical to serial;
actual unique source reads are explicitly batch counters.

3 new tests plus G51–G55 focused 16/16, including full parity, invalid
later plan causes no source reads, foreign namespace, same-packet wrong
expected identity and read query source revocation.

24 actual HKB controlled source panels, 3 independent seeds, 8/32 candidate
anchors × 1/4/8/16 distinct queries with explicit same-candidate inventory.
174/174 per arm (348/348 total) exact full per-query result objects vs
serial and correct conditional/full geometric winner. No HKB mutation.

| Queries per panel | Serial→batch best-first actual calls | Full fixed serial→union | Best-first/full union calls | Median shared speed (lazy/full) |
|---|---:|---:|---:|---:|
| 1 | 150→150 | 378→378 | 150/378 | 0.87/0.87× |
| 4 | 600→232 | 1,512→432 | 232/432 | 1.05/1.71× |
| 8 | 1,200→336 | 3,024→504 | 336/504 | 1.06/1.52× |
| 16 | 2,400→526 | 6,048→648 | 526/648 | 1.34/1.64× |

At 16 queries lazy logical frame+packet bytes3,614,039→791,244, actual
4.56× fewer source calls; full union9.33× fewer than repeated direct.
Compared to the strong full *union*, lazy saves only 18.8% actual calls
at 16 queries (median 1.62× faster in these controlled panels). No
advantage for single-query batch, overhead visible. Source-frame bytes
are logical current-call payload, not RSS. No graph/native or semantic
claim. Prefer explicit batch only where shared scopes justify it.
