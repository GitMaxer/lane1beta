# P52 — train-time physical trajectory: availability effect, semantic and qualification failure
## Actual native run (completed; no promotion)
Pinned common 4b3c39f0d51390fadbec9e7b0521d6777ab43c61, Purple 69a2b1a90c83e98840a9f255ed43c7bb7a7ae146, exact runtime SHA 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Public verified GPT2/BPE 50257, CPU 4×256 native Flat, torch2.6.0+cpu, seed2963, fixed dose mode. The wave1 resource failure is separately retained, not counted here. The completed retry used exactly the same seed and protocol with a larger temporary-files volume; each arm ran ~723s concurrently (not a speed benchmark).

Three arms completed six training waves, 144 native lessons each, 1584 actual training ticks each (720 ordinary + 864 experimental). Combined training 4752 physical ticks; evaluation 3212 (repeat1044, context1120, sham1048), total **7964 real physical ticks**; 805 scored native SLL updates; 360 actual native free calls, all full-vocabulary checks and exact per-call restoration inside P19 passed. Mechanical tests 5/5 use exact pinned native preparation method with fixture ticks, not separate native learning runs.

72/72 source-authorized actual training preparations per arm in waves4–6 (216 total). Each prep actually executed q→pulse→q→unchanged rolled motor, four one-tick native steps, same teacher input and full original decoder windows. True and sham angular pulse cosine ranges .79608381–.79608393 and .79608375–.79608393 (cos(.65)=.79608380); actual norm difference ≤1.1921e−7. Repeat anchor preserves original vector. No treatment in native free inference.

## Held/negative outcome
| Native metric | Repeat | Context | Sham |
|---|---:|---:|---:|
| A3 exact + learned EOS /16 | 8 | 8 | 8 |
| A3 first eventful /16 | 16 | 16 | 16 |
| A4 exact + EOS /16 | 8 | 8 | 8 |
| A5 exact + EOS /16 | 3 | 5 | 4 |
| A5 first eventful /16 | 6 | 10 | 8 |
| A6 exact + learned EOS /16 | 3 | 8 | 3 |
| A6 retained same previously correct held answers /8 | 3 | 7 | 3 |
| A6 newly exact previously incorrect held cases /8 | 0 | 1 | 0 |
| A6 jointly correct opposing-role/context pairs /8 | 0 | 0 | 0 |
| A6 first eventful /16 | 6 | 16 | 6 |
| A6 learned EOS /16 | 6 | 16 | 6 |
| A6 exact / first-eventful | .50 | .50 | .50 |
| Unsupported nonempty output /6 | 1 | 6 | 0 |
| Unsupported learned EOS /6 | 1 | 6 | 0 |
| Unsupported native unique authorized trace /6 | 0 | 0 | 0 |

All six negatives in context output unsupported content plus actual learned EOS (five “Ivy”, one “Mia”); repeat emits “Mia” on one; sham none. Absence of authorized trace and eventless output are not intentional abstention. Context preserves generalized output availability, not joint role discrimination; it changes old retention and one newly correct held case but still loses one originally correct case. All cases are known relational corpus or held combinations/wrappers, **not** new B-knowledge training.

## Actual dose and qualification
| Waves4–6 | Repeat | Context | Sham |
|---|---:|---:|---:|
| ONSET scored /72 | 71 | 72 | 72 |
| STOP scored /72 | 57 | 63 | 53 |
| Actual rounded W-path ONSET | 13.259564 | 13.168244 | 13.160746 |
| Actual rounded W-path STOP | 2.775885 | 2.371534 | 2.155214 |
| All six waves scored | 267 | 274 | 264 |

Same physical/teacher count is not equal actual W path or phase dose. No W-only causal attribution: physical trajectory, physiology, credit and learning co-evolve. 

Strict acquired content gate failed (A3 genuine 8/16, not16/16). Additionally the exact A3 owner SHA differs across arms, despite exact same pristine owner SHA f5e650d46ee708f3a339457915e03b2dce2b0b9480e8a844329c97826d0e796b, all three full common-wave canonical credit SHAs equal and all16 A3 per-case native read/rank/full-vocab score, scoped receipts, free outputs and physical ticks exactly equal. A3 observed-receipt canonical SHA (explicitly excludes owner) ffc025297c90ab97cc50e0b54f22de07ce9e770d601c0f75cd7dbab05cc91a4b.

The original snapshot digester `tools/probes/native_full_vocab_retention.py:digest` uses entire `core.export_runtime_state(reuse_tensors=True,versions={})`. Native `flat.py:export_runtime_state` includes `language_memory_records` through the core tree; `_record_observed_training_pair` stores wall-clock `observed_at` on first training record (native flat lines 4373–4380), and `trainer_handoff.data_sha256` hashes strings and actual tensor bytes, RNG and other runtime state. This is an identified ephemeral field that can cause cross-process trained owner differences. A3 full component before-images were not archived by P19, so cannot prove that **only** timestamps differ. Do not normalize/omit them post hoc or claim exact same trained owner. Strict audit intentionally exits nonzero and preserves diagnostic output.

## Disposition
**NO-GO.** No production change, default, deployment or new GPU run. A conditional performance difference appears with greater output availability and simultaneous unacceptable unsupported emissions6/6; conditional held correctness unchanged and opposing pairs0/8. Strict owner/content gates fail. Follow-up only with exact one-live-A snapshot rollback, pre-registered independent fully acquired owner, matched native actual phase W-path, source/lease-grounded knowledge authority and explicit unsupported nonempty reduction; compare complete answers not merely content onset or learned EOS. The extra prep cannot be trusted as semantic acquisition.

## Reproducible compact receipts
`raw_final/*.json.gz` are individually compressed original final JSON outcomes, synthetic public corpus with native hash/receipt metadata; no raw W owner snapshots or full timestamped wave trace ledgers. Original uncompressed SHA in summary. Independent `qualification.py raw_final/repeat.json.gz raw_final/context.json.gz raw_final/sham.json.gz --out replay.json` reproduced summary bytes exactly; `--strict` reproduces rejection. Per-case A3→A6 flags, unsupported outputs, source trace absence, phase counters and observed receipts in summary. Full wave JSONL (15 MB each, retained local experimental trace) SHA256:
- repeat f8ce30a2ed3e0257bcf85102006d618102e439e5061ce2c4b478b8afb226ea13
- context be6424c0f77cfdf6d94c29609de683ec3ea7c7d7579e40abc6148535633c85cd
- sham 923a9233fb0bbb1d3580e750e1e0511a7f67435a06ddaee41a38376c62fbf0ef
