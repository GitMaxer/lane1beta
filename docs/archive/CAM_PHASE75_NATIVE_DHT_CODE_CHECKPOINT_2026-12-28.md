# CAM LXXV: lossless native DHT SBC checkpoint code table

**Experimental, exact standalone archive envelope; native default and loader unchanged.**

In three authoritative native DHT checkpoint subtrees (episode_slot_codes, episodes_vsa, shard_buckets), canonical tuple-code values are bounded to actual native n_blocks and block_len. Replace each repeated tuple wrapper with a table reference and pack the unique canonical 16-entry 0..63 code vectors into one uint8 tensor. No projection, quantization error, semantic reconstruction, or graph change. Explicit authenticated logical source digest, code-table geometry, uniqueness, complete reference-use accounting and exact decode to the ordinary canonical checkpoint before invoking the existing native loader. Malformed code/index/multiplicity rejects. Archive envelope itself is not a native default checkpoint; requires explicit decoder. No live owner mutations.

## Actual full native checkpoints

Fresh619/631/641 × 8/32 actual native terminal stores (120 total). 1,166 actual training ticks in fixture construction. Native canonical versus explicitly decoded envelope checkpoint restored exactly: 240 matched actual DHT/PPR query pairs across two arms, 576 matched real Life ticks, 12 isolated actual SWR calls, complete normalized native state, load validation and actual downstream evaluation equality. Actual reference tuples1,918, unique code rows708 summed across independent checkpoint envelopes (11,328 uint8 payload bytes).

| Actual canonical serialization | Baseline | DHT code table | Reduction |
|---|---:|---:|---:|
| Whole 8-store raw files |19,828,361B|19,809,923B|0.093%|
| Whole 32-store raw files |21,061,561B|20,981,558B|0.380%|
| Aggregate raw |40,889,922B|40,791,481B|0.241%|
| Aggregate independent zlib |14,419,580B|14,406,007B|0.094%|

The full native files are dominated by unrelated tensors in these small fixtures. Do not extrapolate a DHT-only ratio to whole model checkpoint or general G3.

## Separate larger standalone *native DHT owner* scale control

Actual SBCVSAShardedHippocampus native stores with 16×64 block geometry (public synthetic codes; not whole Life/Flat or G3): 64/256/1024 stores, 1,344 actual stores, 96 matched direct+PPR query pairs after exact native owner tree load, exact logical tree and actual retrieval results. Same deterministic stored native input codes in the original and restored owners.

| Native DHT stores | Baseline raw | Table raw | Raw reduction | Independent zlib reduction |
|---|---:|---:|---:|---:|
|64|109,869B|61,673B|43.87%|34.10%|
|256|434,093B|241,641B|44.33%|38.52%|
|1024|1,805,485B|1,035,881B|42.63%|42.54%|

This supports a scalable exact **DHT subtree** representation, with much smaller absolute benefit for the entire small native checkpoint. No live DHT resident-object compression or end-to-end memory/speed claim. Exact bytes of serialized container may differ after decode/re-save; verified **logical canonical tree and native runtime equality**, not a byte-identical regenerated Torch ZIP.

Source SHA dbae44112ac79944fa7d875bec64b06c84bfcb8310cc9aaa366790f537932c78; [raw gzip JSON](cam_phase75_native_dht_code_checkpoint_2026-12-28.json.gz) SHA 8518993bd8720b8a78430d8d69b86c63c7124d8ee82832f5ea3ce0ecc564cca9; [independent audit](cam_phase75_native_dht_code_checkpoint_audit_2026-12-28.json) SHA 81008d9c92ddce4d575366e1330697dbd081a27e18c260bcb85cab6a2ad99118.

Research context: [HippoRAG](https://arxiv.org/abs/2405.14831), [Lossless Compression for LLM Tensor Incremental Snapshots](https://arxiv.org/abs/2505.09810), [AdaCheck](https://www.usenix.org/conference/fast26/presentation/liu-weijie). This is an exact code-dictionary representation on an existing native DHT owner, not a new HDC encoding or a distributed LLM checkpoint implementation.

## Regression gates

Focused 1 passed. CPU contract + CAM: 3,410 passed, 8 skipped, 15 subtests passed (409.70 seconds); NightLab/native generation: 1,007 passed (90.84 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
