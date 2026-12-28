# CAM LX: integrated exact native event bank, episode frames and checkpoint reference delta
**End-to-end integration test of existing default-off storage mechanisms; exact native behavior and measured combined storage benefit.**

Load actual native common historical events from a real trained checkpoint; use native UINT8 event-bank packing (XLI), exact terminal episode checkpoint UINT8 carrier (L), byte-level checkpoint reference delta (LIV), and optional actual runtime episode-frame owner replacement (XXX). Unlike separate microbenchmarks, exercise all mechanisms in one native workflow. Restore the exact previous native reference file; encode/decode target archive against it with authenticated base, target and delta SHA; require byte-for-byte reconstruction before actual native checkpoint admission. Compare dense, combined checkpoint, and combined plus runtime episode owner replacement. All use actual source history and terminal episodes from native training, then identical native DHT direct+PPR queries, Life read ticks, one isolated native SWR call, and 16 actual historical local readout-only SGD updates. No extra physical replay ticks, no real sleep bout asserted.

## Results

Fresh seeds359/367/373, terminal bank loads8 and32; 6 actual fixtures, 120 terminal episodes and 142 captured historical records summed across fixtures. Three actual storage arms each fixture: 864 matched real Life ticks, 360 native DHT+PPR query pairs, 18 isolated SWR calls, 288 actual historical readout-only writes, all exact normalized logical state, native query/transition/apical and replay receipts, and checkpoint validation. Dense owner references released: 142 original historical feature tensors and 960 original runtime episode tensor objects, verified actual weak references. Each packed history decodes to the exact source bank; each runtime episode-frame bank decodes to the exact source episode tree. Normalization only the actual checkpoint location metadata and exact event-bank representation, not values/weights; original archive reconstruction is byte-for-byte exact.

| Metric summed over 3 fresh fixtures per load | Load8 | Load32 |
|---|---:|---:|
|Dense checkpoint B|20,035,569|21,281,637|
|Combined checkpoint B|19,876,437|20,758,553|
| Whole file reduction |0.79%|2.46%|
| Independent target zlib6 B|7,094,699|7,580,643|
| Reference delta B |705,708|4,563,432|
| Additional delta vs independent zlib target |−90.05%|−39.80%|
| Two independently compressed files B |14,190,004|14,675,997|
| Compressed reference+delta B |7,801,013|11,658,786|
| Pair total reduction |45.02%|20.56%|

Aggregate whole uncompressed combined file reduction 1.65%, additional delta vs independently compressed combined target −64.10%, compressed-reference pair reduction 32.59%. Independent zlib6 combined checkpoints are actually 6,045 B **larger** in the aggregate than independently zlib-compressed dense targets; do not claim independent zlib improvement here. The exact reusable reference drive is what saves the trajectory storage. Load8 has the same trained logical checkpoint state with representation changes; load32 adds real new-wave training and24 actual terminal episode stores, hence more changed bytes. Reference base must be available and authenticated.

Accounted historical feature owner/tree: 489,574→282,502 B (−42.30%). Optional runtime episode tree: 877,369→162,348 B (−81.50%). These are explicit narrow-accounting numbers, not process RSS or full model active memory. G3 master not available; actual small native checkpoints and CPU tests only. No overwrite of an existing checkpoint, no automatic production activation.

Independent audit compares actual native receipts, exact archive/owner source identities, v2 shared body/header/logical segment size accounting and both compression baselines. Source SHA b06c993f4558f1733462e955b023b6169488e1eb5e5c63b9751c858380351798 (same runtime as LIX; this phase adds integration probe/test without new runtime hooks). [Raw gzip JSON](cam_phase60_native_combined_storage_2026-12-28.json.gz) SHA 54cf214a181f07425cad5aaf4ab4d4c2b27893d1703b238b1a503d422f0813a0; [independent audit](cam_phase60_native_combined_storage_audit_2026-12-28.json) SHA ce0ad78d4466303a03cfaa2342d7052ce1607709db2e914bd7972c439e10c681. The actual integrated focused test passes.

## Research and prior mechanisms
- [ZipNN: lossless compression](https://arxiv.org/abs/2411.05239), [ULPack reference-conditioned compression 2026](https://arxiv.org/abs/2610.14184), [NeuralZip reusable setup 2026](https://arxiv.org/abs/2610.09916), [Brevis tensor compression as program synthesis](https://arxiv.org/abs/2608.02162): motivate exact representation/reference-specific accounting; our v2 exact archive codec is distinct.
- [PyTorch serialization documentation](https://docs.pytorch.org/docs/stable/notes/serialization.html): checkpoint storage layout and trusted load boundary. [LIV exact trajectory report](CAM_PHASE54_NATIVE_TRAJECTORY_DELTA_2026-12-28.md), [LVIII physical eligibility carrier](CAM_PHASE58_NATIVE_ELIGIBILITY_FRAMES_2026-12-28.md); eligibility carrier is not included in this three-way persistent storage experiment.

G3_tested=false; release_permitted=false.

Local CPU contract: 3378 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
