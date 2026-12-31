# Y278 — atomic source-batch acquisition/revocation and shared proof frontier

Y277 path-local updates keep unrelated logical sources independent, but sequential multi-source updates still copy indexes and publish intermediate roots, which can partially commit before a later operation refuses. Y278 adds an explicit bounded atomic batch to the detached exact archive (both flat and Patricia). A batch stages all distinct source revisions, content blocks and reference counts once. One current-root seal is published only after all checks succeed. For existing Patricia leaves, traverse common paths once; for new keys, canonical insertion. Batch updates preserve the identical final logical root to sequential successful operations. Invalid revision, duplicated source, stale root, invalid frame or failed later operation leaves the current root and frame references unchanged. In-memory transaction only, not a durable journal or authorization to mutate actual source evidence.

Proof frontier commits to shared branches once. A verifier supplied current trusted owner/encoder/root, exact old source values and new values can verify all selected existing sources and calculate the final candidate root without any unrelated source metadata. The caller must enforce source revision/authority and atomically publish. Old proof does not authorize a new root. [Multi-update sparse Merkle work](https://arxiv.org/abs/2310.13328) motivates batching; this is a measured path-sharing approach for our compressed source trie, not a claimed implementation of that paper.

Actual six Y268/Y272 native archives, 300 independent source manifests: 300 mixed replacement/revocation operations on disposable copies, 39 batches matched sequential and independent roots; 39 stale batch proofs and six later-failure atomic transactions refused; six exact snapshots reopened. 872,448 protected active FP32 coordinates bitwise equal. Individual source proof JSON total 157,290 bytes → shared frontier 83,530 bytes (−46.90%). Replacements reuse original physically observed receipts with a new logical generation for storage lifecycle, not new factual observations.

## Separate explicit 32,768-source repeated-record scale fixture

| Batch | Sequential indexed operations | One atomic batch | Shared proof bytes vs individual | New path nodes vs sequential path count |
|---:|---:|---:|---:|---:|
| 16 | 3.53 ms | 2.22 ms (1.59×) | −18.24% | −21.97% |
| 64 | 12.70 ms | 5.34 ms (2.38×) | −32.22% | −34.27% |
| 256 | 53.43 ms | 16.61 ms (3.22×) | −47.13% | −47.74% |
| 1024 | 290.78 ms | 73.02 ms (3.98×) | −60.89% | −60.21% |

Synthetic keys replicate an actual archived payload, not 32K independent observations. One timed mixed operation batch per size, no whole-organism claim. Full detached bank operations include validation, refcount staging and commitment. Strong comparator is already accelerated Y277 indexed sequential implementation. Both roots and references independently checked. No native learning, automatic deletion or factual authority. Four unit checks on multiproof/batch behavior plus regression suite for previous archive banks.

[Actual and scale measurements](results.json), [proof implementation](multi.py), [atomic transaction integration](../y276/bank.py), [proof tests](test_multi.py), [transaction tests](test_batch.py).
