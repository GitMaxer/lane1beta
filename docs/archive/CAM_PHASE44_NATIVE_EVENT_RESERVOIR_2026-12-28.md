# CAM XLIV — ограниченное хранение native event records по реально применённой пластичности

**Статус:** explicit diagnostic, default off. Не G3.

## Механизм

HOLA-inspired bounded exact event reservoir: полная запись фактических local readout events сохраняется в прежнем режиме. Новый вариант ограничивает число retained feature rows; prioritet — **реально применённая** норма `||Delta W||_F`, не предварительный loss, target identity или оценка будущего ответа. Перед native update временно сохраняется исходный observed event, после actual projector write записываются applied norm и exact W SHA. Выбор top-k по (norm, −physical tick), конкуренты — deterministic uniform и recent; chronology внутри банка сохранена. Native event receipt + physical tick + source + hash доносят provenance до прежнего readout-only replay. В owner хранится только ограниченный банк; внешняя diagnostic instrumentation хранит полные audit receipts, не claim сокращения process peak RAM.

## Фактический эксперимент

Fresh seed73/79/83, matched actual old and new training wave physical plan: 472 старых +1290 новых native ticks на руку суммарно по трём seed; те же реальные gate rows. Normalized whole state идентичен между руками, исключения только treatment bank, observed_at wallclock, ephemeral memory_stamp (Python tensor IDs/version counters), проверены diff. 125 actual observed historical events: 41/39/45. Budget16/seed. Full/delta/uniform/recent одинаково по 16 actual native local SGD replay updates/seed: 192 writes суммарно, новых physical replay ticks0. Independent audit пересчитал top-k из actual applied norm, deterministic random, recency и все actual W updates. Full bank и no-replay distinct controls.

| Arm | Retained | FP32 feature B | Accounted owner B | Old conditional /72 | New /102 | Fresh /66 | Free old/new/fresh (24/36/24) |
|---|---:|---:|---:|---:|---:|---:|---|
| no replay | — | — | — | 36 | 39 | 24 | 4/3/1 |
| full | 125 | 258000 | 426557 | **47** | **46** | **30** | **7/4/2** |
| delta | 48 | 99072 | 178080 | 35 | 38 | 22 | 4/3/0 |
| uniform | 48 | 99072 | 178712 | 35 | 38 | 22 | 4/2/0 |
| recent | 48 | 99072 | 179664 | 35 | 39 | 20 | 5/4/0 |

Delta retention уменьшил FP32 features на 61.6%, accounted owner на 58.25% относительно full; это не подтверждает сохранение способности. Historical retained-feature correct: full82→99/125, delta28→34/48, uniform36→37/48, recent28→36/48 — разные subsets, нельзя трактовать как единый тест. **Отрицательный live результат**: ни одна ограниченная политика не достигла full; delta не превосходит random или recent, даже no-replay по условным live позициям немного лучше. Никакой promotion. All both-correct free fork pairs=0.

Source SHA 7612a28b8e77a9fea82a3bb20ebd75f29d99c8cdf0c20beeeb6fda6e3f0d442e. Raw [gzip JSON](cam_phase44_native_event_reservoir_2026-12-28.json.gz) SHA aef86fb32b2b552ab07190527ff03e4709320a1a954f098febd8d395b3843a1d; independent [audit](cam_phase44_native_event_reservoir_audit_2026-12-28.json) SHA c93c4e98c0f35f6c214aa257f491d277b5aa190731ceeb59140eadb96bdd6bf0.

## Research

- [A Hippocampus for Linear Attention, 2026](https://arxiv.org/abs/2607.02303), [official HOLA implementation](https://github.com/scale-lab-ai/HOLA): actual delta-rule committed residual magnitude retains hard-to-compress associations. Здесь native SLL local update applied norm, не перенос architecture.
- [Compressed latent replay for SNNs](https://arxiv.org/abs/2407.03111); [GradMem ICML 2026](https://proceedings.mlr.press/v306/kuratov26a.html); [Learning to Replay, 2026](https://www.sciencedirect.com/science/article/pii/S0031320326017097): content selection and actual write costs. No external LLM/BPTT.
- [Google Language Models Need Sleep, 2026](https://arxiv.org/abs/2606.03979): upward consolidation, not reproduced; local actual feature receipts enable future measured transfer.

G3_tested=false; release_permitted=false.

Regression: CPU contracts + CAM 3312 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
