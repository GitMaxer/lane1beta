# CAM XLVIII — точный битсет-индекс bitemporal metadata и native DHT/PPR

**Статус:** explicit derived index, default-off native scan preserved. Не G3.

## Механизм

Основой остаётся Phase XXV native version ledger: caller-declared факты, физическое время acquisition, отдельное valid time, контекст, явный supersession. Никакого извлечения «истины» из текста. Для каждого immutable FactKey:
1. Sorted acquisition clock prefix mask \(K(t)=(1\ll\mathrm{bisect\_right}(T,t))-1\). Native integer clock не переводится в приближённый float.
2. Half-open validity boundary sweep, mask \(V(v)\): на границе удалить ended intervals и добавить started, open interval не истекает.
3. Предварительно рассчитанные explicit ancestry masks \(S_i\) по same-key earlier supersedes (transitive closure).
4. Actual query candidates \(C=K(t)\land V(v)\), \(A=C\land\neg\bigvee_{i\in C}S_i\). Декодируем прежний exact VersionResult: no acquired / no validity / explicit unknown / conflict / known, sorted support ids. Никакого majority guess.

Read-only compiled index owns the exact immutable original ledger object, not another copy; native index mode optional, type/ledger object checked. Native DHT resident content/address/chronology attestation и candidate prefilter/PPR **не изменены**. Metadata index не увеличивает eligibility или создаёт semantic content. Complexity O(log n + applicable set-bit count), bounded512 records, measured actual fixture up to64.

## Реальный нативный эксперимент

9 fixtures fresh seeds151/157/163 × loads8/32/64, **312 actual terminal native language-version stores, 1872 real training ticks**, explicit interleaved fact keys (1/4/8) and half-open finite/open validity, corrections, unknown, independent conflicts. Exact same native owner and cues.

- **58,905/58,905** metadata queries exact with original ledger and independent closure oracle (39,366 known; 13,950 unknown; 5,589 conflict). Grid valid-time boundaries × actual acquired ticks and just-before.
- **1,170 matched native query pairs**, actual DHT prefilter + native PPR both compiled/scan (=2,340 actual paired path calls), exact native outputs including order and actual receipts. 702 no eligible candidate; zero positive DHT/PPR in those cases. 446 native PPR nonempty. Independent PPR equation matched score/id in all cases; 4 rounded score ties could reorder in independent accumulation, native scan/compiled output order still identical, disclose distinction. 9 actual native oldest-address evictions: historical ledger remains known, native eligibility correctly known_not_resident.
- Metadata-only median speed, three repetitions each alternated order on same concurrent CPU:
  - load8: 1.50–1.63× (765 queries all seeds), derived index accounted estimate 1,412 B/fixture.
  - load32: 2.51–3.56× (11,700), 4,856 B/fixture.
  - load64: **3.90–4.60×** (46,440), 9,576 B/fixture.
  - compile measured ~.0013s first small fixture (includes import), .000086–.000168s larger. No end-to-end DHT/organism latency claim. Index memory estimate counts mapping/tuple containers + integer bit masks, excludes shared native record owner and Python allocator/process overhead.

Source SHA 2ba9af3faea1864387ee4764af3b596b81ab32525e2275eb45f535c1b4bf1381. Raw [gzip JSON](cam_phase48_native_compiled_version_2026-12-28.json.gz) SHA 7e2fdf9c13dc7f92fc30ed88436baede3ecd3a088ae432b040e603f178bb389e, independent [audit](cam_phase48_native_compiled_version_audit_2026-12-28.json) SHA 058e600b7b982c2ecad32d387a88970edd031a595cc397bd511b6b479bba872f. Unit fuzz includes acquisition clocks above 2^53 and shared boundaries. Exact read-only native owner identity after query; only explicit eviction modifies disposable owner and restored afterward.

## Research

- [Temporal-Semantic Hierarchical Memory, 2026](https://aclanthology.org/2026.emnlp-main.1034/) and [Temporal Order Matters / SegTreeMem, 2026](https://arxiv.org/abs/2606.04555): temporal indexing motivation.
- [Structured Episodic Event Memory](https://aclanthology.org/2026.acl-long.277/), [MAGMA](https://aclanthology.org/2026.acl-long.1709/), [APEX-MEM](https://aclanthology.org/2026.acl-long.749/) — structured provenance and temporal retrieval, no external LLM in this implementation.
- [CoMMA](https://aclanthology.org/2026.aacl-long.88/): explicit conflict/abstention, not latest-wins.
- [Bitemporal graph native memory preprint](https://arxiv.org/abs/2607.26520) — distinct valid/acquired times. Exact metadata acceleration designed for the existing immutable VersionLedger and native DHT ownership, not reproducing external systems.

G3_tested=false; release_permitted=false.

Local CPU contract: 3318 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
