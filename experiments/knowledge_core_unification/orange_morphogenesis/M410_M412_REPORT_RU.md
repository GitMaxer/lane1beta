# M410–M412 — компактное хранение HMT source witnesses и два профиля поиска

Три actual native GPT2 encoders на phase, полные 50,257 token rows/seed. Pinned GPT2 vocab/merges. Исходный canonical uint8 source 40B/token — 2,010,280 B. HMT float32 12,865,792 B — derived sketch, не заменяет authority. Никаких изменений native runtime, source weights unchanged.

## M410: локальные палитры адресов

На каждый модуль independently sorted unique dictionary из фактических 5-byte sets + bit-packed codes; если raw меньше, сохраняем raw. Для contiguous token IDs не храним отдельный массив в архиве. Immutable bounded canonical binary, trusted archive SHA, native source generation и точный full address digest; при restore проверяем canonical bytes и полный identity (временно восстанавливаем raw, это не обещание streaming RSS). HMT coordinates восстанавливаются суммой тех же LUT values один раз на словарный шаблон.

- 1,485,393–1,487,073 B full archive (-26.0–26.1% к canonical raw, уже 8.6× меньше отдельно хранимого HMT float32, но сравниваем разные representations).
- Modules0/1 ~2040 dictionaries, 11-bit codes; module2 ~3010,12-bit; 3/4 raw; tail ~30k,15-bit.
- Cold restore .319–.342s, random1024 reads .470–.702ms, coordinate rebuild 46.5–50.6ms vs direct 75.1–83.4ms (~1.56–1.65×). 6,030,840/6,030,840 address entries, 9,649,344/9,649,344 coordinates, 3072/3072 selected rows exact. 2/2 tests including tampered bytes, source mismatch, zero-bit dictionary, mixed raw/palette.

## M411: prepared index over dictionary patterns

Exact postings over unique local records, prepared compact code gather. Indexed top-k source witnesses reconstructed only for winners. Global M407 hot index remains fastest; M411 memory-prioritized option:
- ~3.985–3.990 MB of logical hot buffers (IDs, dictionaries, prepared codes, postings, offsets; archive separately) vs M407 6.441 MB, -38.0–38.1%.
- Build .0112–.0133s vs .093–.136s after source archive available; no whole-runtime or RSS claim.
- Exact score .571–.643ms vs flat .144–.180ms (3.57–3.97× slower), top16 1.00–1.11ms vs .56–.60ms (1.79–1.86× slower). Choose M407 for throughput, M411 for memory. All 4,824,672 scores, 1536 returned top-k exact across three seeds; 1/1 test mixed blocks and actual alias tie.

## M412: combinadic cold source v2 envelope

Canonical 5-of-256 set has C(256,5)=8,809,549,056 possible codes; colex rank sum C(b_i,i+1) needs 34 bits, preserves full addresses. Per module choose a combinadic dictionary plus indices or raw combinadic ranks, whichever smaller. No sketch used as witness. Cold restore reconstructs byte-identical M410 v1 owner and checks external source+address+archive SHA and canonical v2 re-encoding; v1 remains valid.

Real full vocabulary 3 seeds: v1 1,486,843–1,487,218 B, v2 1,311,880–1,311,905 B (11.8% smaller than v1, 34.7% smaller than raw). Restore cost v2 .780–.867s vs v1 .331–.348s, candidate for cold archive not hot path. 6,030,840 address entries +9,649,344 HMT coordinates exact. 2/2 tests boundaries 0 and C-1, tamper, exact v1 recovery.

These are reversible representations and storage/read tradeoffs, not learned semantics, whole organism throughput, hardware energy or new native defaults.
