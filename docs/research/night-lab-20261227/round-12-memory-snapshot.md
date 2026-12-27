# Round 12 — absent legacy DHT reverse adjacency must not inherit receiver state

Base 1c4a760c7f26fe6581be765cecfebda326ebfb00. CPU PyTorch 2.6.0 one thread. **Rank E5 I3 C1 R1 = 13**. Concrete portable-memory compatibility restore defect, not a new graph rule, checkpoint format or global cache migration.

## Actual defect and minimal fix

The DHT forward graph ppr_adj is authoritative. _ppr_incoming is its reverse adjacency cache, lazily rebuilt when absent. Existing compatibility load of runtime objects retains attributes not in a source image, which is intentionally necessary for some partial snapshots. However old portable DHT images can omit _ppr_incoming, and when loaded onto an existing DHT the receiving organism's unrelated reverse map is incorrectly retained.

Actual in-memory torch.save/load(weights_only=True) used a source DHT containing episodes0/1 and receiver containing10/11. Source portable image omits only the optional reverse cache. Baseline restore has a different raw SHA than the portable data and new cold owner. Actual next store at capacity evicts ID0 but leaves orphan directed edge **1→0** in ppr_adj and stale reverse keys10/11. Query-time PPR filters dead IDs, so the defect does not imply immediate wrong decoded output; it does corrupt durable graph integrity.

The candidate removes only this receiver attribute when the restored object is SBCVSAShardedHippocampus and source omits _ppr_incoming. Existing DHT lazy rebuild runs at first graph write. Current-format snapshots with present cache retain it exactly. Valid saved current state SHA/format unchanged, including signed zeros and cache bytes; no global cache exclusion, no weakening digest or new graph mutation. No checkpoint files written, no GPU, no trainer or main edits.

An intentionally present-but-stale source reverse map still reproduces orphan 1→0 in **both** versions. This is explicitly unresolved: reconstruct/validate that cache with a versioned compatibility contract before any migration to cache-free portable format; don't misreport this targeted fix as validation of arbitrary present corrupt state.

## Evidence

- 4 focused tests: two legacy omission cases (normal clone and reuse-current-tensors) fail baseline then pass candidate; two valid current portable DualHippocampus signed-zero/caller ownership cases pass both. Candidate legacy restored raw SHA equals portable image and new cold owner; after actual capacity eviction complete state/graph/PPR parity with cold owner, no orphan. Source stays exact.
- Targeted relevant real memory/portability/path/PPR tests: **171 passed, 1 skipped**, no failures (8.74s).
- 6/6 ordinary valid current portable DualHippocampus baseline/candidate exchanges exact raw JSON receipts (three seeds, clone and reuse-current modes), full source/restored/serialized memory SHA, signed-zero EC/DG/CA3/query/cortical-trace bytes, chronology, role codes, graph, following legitimate receiver mutation/eviction and unchanged source/snapshot. No data masking or tolerance. A real stale present source is separately included in evidence as a negative result.
- Raw paired receipt digest covers compact sorted JSON of ordinary_shared_records. Reproduce focused tests with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_12_memory_snapshot.py. The same public synthetic reproduction script round-12-memory-snapshot-repro.py can be run from exact base and candidate repository roots.

## Diagnostic: redundant reverse-cache cost (NOT applied)

Actual public DHT stores and links, query-local diagnostic export excluding only reverse cache versus current full export, same unchanged owner. Five alternating process CPU-time export observations per method; serialized size from torch.save(BytesIO). No format or digest changes to production code.

| Episodes | Directed edges/reverse entries | Current bytes | Diagnostic omit bytes | Saved bytes |
|---:|---:|---:|---:|---:|
| 128 | 2,795 | 221,344 | 211,232 | 10,112 (4.57%) |
| 512 | 13,122 | 921,888 | 870,880 | 51,008 (5.53%) |
| 1024 | 26,722 | 1,865,248 | 1,754,976 | 110,272 (5.91%) |

Median process CPU export ms: 49.30→31.80, 183.43→91.23, 324.10→427.21 respectively, heavily noisy/contended. No reliable universal speed gain: largest diagnostic actually slower. Report bytes as measured, do not claim throughput optimization. Omitting derived reverse data would change existing snapshot identity; requires explicitly versioned migration and fresh exact-anchor receipts before adoption. The production patch does **not** apply it. Raw repetitions, state SHA, and diagnostic script are attached. No full G3 or T4 performance claim.

## Independent evidence correction and replication

Root re-execution found a reporting-only alias: the probe's `graph(d)`
returned the live `ppr_adj` mapping, so later eviction mutated previously
recorded initial graph fields. It is now defensively deep-copied at receipt
time. This changes neither runtime code nor the tested state digests. Both
exact base and combined candidate were independently rerun. Initial forward
graph now correctly records 0→1 and 1→0, live [0,1] in both, before eviction.
The 6 ordinary raw receipt rows remain exactly equal between versions
(corrected compact SHA
`48c62ca9335e8208ab974a96ad1d1bb2facd8cb76555df8150b982226b70f3a9`).
Legacy absent case restored candidate SHA equals portable
`326da8e03fd343c67ebfc914817ebe84c74349cb4a5ade1ca5ab05223b766439`;
baseline restores the different SHA
`bb8794e322d06fbc2ff5e5e39595d5e2712cab596cc520d5b22f240a8fafaffe`.
Only baseline leaves the orphan after legacy eviction. The present-stale
control leaves the orphan in both versions. Corrected raw paired evidence
replaces the erroneous pre-mutation report fields, with the original
candidate commit retained in branch history.
