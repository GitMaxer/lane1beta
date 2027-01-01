# Быстрый мост Blue/Yellow: полная выдача, сериализация и независимое получение

Ранее `SessionV2` ускоряла только detached M-query. Теперь отдельный `Endpoint` объединяет этот exact search с прежним canonical v1 interchange. Каждый конец независимо строит свой `SessionV2` на одном локально доверенном текущем concrete carrier (`BodyInterface` или `CompactGate`); нет кеша результатов, переданного frame-to-authority shortcut или доверия к принятому содержимому. `_frame` вычисляет все допустимые конкуренты из уже source-completely-issued M, live-проверяет отображаемые source receipts и передаёт точный frame в тот же canonical envelope. Receiver отдельно повторяет запрос/score/proof, сопоставляет ВСЕ байты canonical frame/envelope (после compact pin-table reconstruction), проверяет owner, epoch, M generation, source directory, request/policy и статус. Никаких токенов, logits, новой source/answer/action authority. Read/factual bridge без изменений; value source receipts и независимые route resonances остаются отдельными. При pending память отсутствует: только стандартный typed `pending_memory` proposal refusal; endpoint после любого нового source epoch либо нового M требует явного rebind, даже если предыдущие M SHA и directory совпадают. Предыдущий frame из уже другой source epoch/codec отклоняется. Это detached исследование, не подключение к реальному native Blue/Yellow.

6/6 focused tests: пять реальных codecs exact v1 wire and compact snapshot; отдельные sender/receiver; скрытый конкурент с top_k=1 и rehashed подмена не принимаются; same-M/directory source-only advance; stale endpoint; hard-budget pending refusal and reissue; wrong kind/policy/foreign own-body session; no authority + live source revocation. Prior SessionV2 full source completeness tests stay mandatory.

## Matched full interchange benchmark
3 независимых свежих source worlds 24/48/72 addresses ×4 carriers×4 source lifecycle phases×18 predetermined requests = **864/864 full wire + packed wire + receiver Verified results exactly identical** to ordinary bridge. Source requests are explicitly capped at 256 pages so flat isn't artificially rejected at 64; each phase includes multi-route identical input, top1/4/16. Calls interleaved per query; actual full issue+pack+receive timings, exact complete candidate set and proof. Separate untimed counted pass measures source factual reads on each end: 68,760→9,232 (−86.57%). Summed time across all 864 matched calls 17.27% lower, including all canonical serialization, strict compact reconstruction and independent read. Two endpoint setup costs also recorded, not silently discarded. No claim independent native activation or HD faster than flat. 

| Corpus / codec | Baseline→fast source reads | Fast/base total | With two-end setup | Median base/fast ms |
|---|---:|---:|---:|---:|
| 24 stock | 3000→760 | 0.919 | 0.921 | 45.19 / 39.04 |
| 24 hybrid | 3000→760 | 0.868 | 0.871 | 102.16 / 90.15 |
| 24 compact | 3000→760 | 0.891 | 0.896 | 54.21 / 46.94 |
| 24 flat | 3000→760 | 0.704 | 0.712 | 19.35 / 11.69 |
| 48 stock | 5532→772 | 0.837 | 0.838 | 84.01 / 68.99 |
| 48 hybrid | 5532→772 | 0.922 | 0.924 | 136.61 / 123.18 |
| 48 compact | 5532→772 | 0.847 | 0.850 | 223.36 / 191.05 |
| 48 flat | 5532→772 | 0.578 | 0.590 | 35.22 / 21.19 |
| 72 stock | 8658→776 | 0.815 | 0.817 | 97.95 / 79.43 |
| 72 hybrid | 8658→776 | 0.840 | 0.843 | 123.98 / 101.43 |
| 72 compact | 8658→776 | 0.804 | 0.807 | 129.19 / 103.54 |
| 72 flat | 8658→776 | 0.549 | 0.558 | 49.95 / 25.94 |

Traced allocation peaks per example in `results.json`; no total process RSS claim. CPU only and shared environment timing, not a held independent scientific accuracy gain. Flat strongest speed control; geometry-specific gain varies. Source authority verification on complete issuance was not relaxed. Reproduce from repo root: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.purple_hkb_fast_bridge_jan01.test_bridge`; `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.purple_hkb_fast_bridge_jan01.benchmark`. No runtime default or common/main changes.
