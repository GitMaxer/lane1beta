# G6 v3 — stage3 stock: прямая relation-supervision после освоения badge

Полный stage3 stock arm, строгий acquired owner restore проверен. Поток 163,708,479 байт, 2124 полных записей, SHA256 `1d9877a680fe943b3478105229683552af6a337b81bc924b3c0502f64907e5b3`, geometry/sham ещё не завершены. 96 relation lessons (960 native train ticks), исходный owner с 5 квалифицированными hidden badge. На stage3 новые метки даются в train supervisor: 30/48 train source имеют prior-qualified badge, 18/48 получают раньше неквалифицированный target; каждый два раза. Поэтому stage3 accuracy 28, а prior-retention accuracy исключительно на прежних20; unknown4 без метки.

| Показатель | Zero stock | Stage3 stock |
|---|---:|---:|
| Prior-qualified held relation exact | 11/20 | 8/20 |
| Newly supervised (не prior) held exact | не оценивается | 5/8 |
| Всего relation exact, с новым supervisor | 11/20 | 13/28 |
| Prior both-role/opposite-query exact | 0/8, 0/8 | 0/8, 0/8 |
| Все distinct supervised target pairs | — | 0/14 role, 0/14 query |
| Direct held old answer exact, 16 checks | 13/16 | 9/16 |
| Direct strict retained old refs | 5 | 2 |

Сохранились R00, R01; потеряны R02, R03, R09. Новых strict direct refs нет. Все32 relation и16 direct retention windows eventful first + EOS. Actual free ticks 256+150 соответственно. 116/192 writer positions scored; W-applied sum20.405735, Mesh encoder applied1.004330. Все96 actual CA3 writes merge существующие16 rows, 6 rows now cross-ref/cross-teacher, exact prepared q join96/96, без разрыва W и bank chains. Впервые появление 5/8 previously-unqualified supervised outcomes не означает zero-shot перенос, и произошло ценой потери ранее освоенных отношений. Результат stock отрицателен по совместному learning+retention gate. Оценка геометрического решения требует фактических полных двух иных arms.

Воспроизведение: `python3 audit_retry.py RETRY.jsonl --original ORIGINAL.jsonl --vocab GPT2/vocab.json --prefix-bytes 163708479 --out stage3_stock_prefix_result.json.gz`; frozen source manifest SHA256SUMS_AUDIT_SOURCES_FROZEN.
