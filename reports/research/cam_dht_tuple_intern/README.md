# CAM XCI DHT tuple compactor — detached hardened review

Exact published receiver `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`, source CAM issue #43 head `d89935296f322d0ec5d224cd1da6941c4bd4abbd`, standalone patch blob `db653437dcef59440e95322aab80f0f1c5a9b7a2`. Selective detached port to the existing `tools/probes/cam_research` namespace; no runtime source or default hook changed. This does not edit native archives or qualify any live memory, loader, model or checkpoint path.

The explicit call requires both `disposable=True` and `quiescent=True` (caller attestations, not a lock), exact native DHT type and complete logical owner digest. Preflight rejects noncanonical owner data and bounds total references, code elements, owner nodes and conservative staging bytes **before copied trees/digests or staging containers**. Size is four times repeated shallow owner traversal including all scalar/container payloads; a conservative engineering estimate, not guaranteed allocator/RSS prediction. Stage replacement containers, verify complete owner digest and compaction counts before installation, revalidate original digest, then replace only three containers. Final logical and identity-count check rolls back original three container identities if it fails. Digest covers all owner attributes, including allocator, counters, graph and derived cache. Immutable tuple identity alone changes, not values; external container aliases and concurrent access explicitly unsupported. Default limits are conservative and do not claim all nominal 9600-store owners fit.

Focused 9/9 CPU tests passed (2.96s, 237.465MiB peak): actual 64-at-capacity owner, 64 matched direct/PPR pairs before and again after compaction and after three genuine evictions/new stores, exact complete owner digest, stale counter digest and invalid tuple type refusal, missing attestations, low budget before digest, staged and post-commit injected fault rollback. Separate final 1024-store detached native DHT bench: 32 direct/PPR matched query pairs, genuine eviction of0 and append1024, exact complete owner digest after subsequent write. 16,358 tuple refs, 261,728 elements unchanged; unique tuple owners 12,288→8,192, same 8,192 values; shallow tuple bytes 2,064,384→1,376,256 (−33.33%). Preallocation estimate 73,768,620 bytes, peak process RSS 254.977MiB across both owners and whole benchmark, 8.37s one CPU thread. RSS is an observed absolute process peak, not a measured reduction. Synthetic receipt `native_1024.json`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/tests"
python -m pytest -q tests/test_cam_dht_tuple_intern.py
python -m tools.probes.cam_research.cam_dht_tuple_intern_benchmark
```
