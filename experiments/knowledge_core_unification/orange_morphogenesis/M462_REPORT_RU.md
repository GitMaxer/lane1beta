# M462 — пакетное живое чтение с неизменной проверкой каждого источника

Поверх Wave20/M449: bounded batch 1..65536 exact integer IDs, один current session/epoch check и один lock для всего чтения, при этом каждый реально найденный frame проходит тот же decode, SHA/checksum, source owner и address verification. Explicit allow_missing=True возвращает None лишь для отсутствующего/исторического ID, не проглатывает corruption/owner errors. Порядок, дубликаты exact; при неверном ID или stale/foreign lease операция целиком отказывает. Unit tests 5/5 с предыдущими lifecycle/source-bank tests, в том числе пакетный порядок, duplicate, malformed IDs и старый lease.

Реальные 16 384 reference frames (GUM/PUD+GPT2 source codebook), 3 независимых seed, 3 эпохи и 8 192 заранее выбранных ID/epoch; две native encoder updates в каждом owner. 73 728 уникальных query decisions (38 375 active, 35 353 missing), **221 184/221 184 на каждый метод** с тремя interleaved timing repeats, одинаковая последовательность и все actual frame SHA / addresses / refusal decisions exact. Все девять panel medians быстрее legacy двойного линейного поиска.

- Bare binary: median 4.51× (4.10–4.64×), aggregate 4.33×.
- Updated single lease: median 3.99× (3.54–4.61×), aggregate 4.13×.
- Batch lease: median 4.73× (4.39–5.24×), aggregate 4.68×.
- В сравнении именно с новым single lease: batch median 1.20× (0.95–1.41×), aggregate 1.13×, 8/9 панелей быстрее.

Median каждого panel из 3 замеров, raw trials в JSON, неизменная политика чтения. Это CPU read-path только: не whole-organism acceleration или измерение энергии. Preparation и source inventory вынесены отдельно. Пакет полезен для множества одновременных запросов; одиночные операции сохраняют прямой API.
