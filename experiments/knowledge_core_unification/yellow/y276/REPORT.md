# Y276 — owner-scoped content sharing with independent source lineage

Scientific motivation: [Venti, FAST 2002](https://www.usenix.org/conference/fast-02/presentation/venti-new-approach-archival-data-storage) demonstrates content-addressed shared archival blocks; [selective deletion under global deduplication, FAST 2013](https://www.usenix.org/conference/fast13/technical-sessions/presentation/strzelczak) motivates independent logical references and careful removal. Our implementation is a small **owner-local in-memory** copy-on-write transaction, not either distributed storage system, secure deletion, or native factual authority.

Build a bank from exact original FP32 physical frames. Deduplicate active frames by full-byte equality after SHA-256 match, never merge source/trajectory identity. Physical clock and winner counts retained. A source generation has its own witnesses and records. Whole-source replacement stages all validated blocks and links before atomic root publication. Revocation unlinks that generation, frees only unreferenced blocks, and retains a tombstone; a later generation can reacquire. Read requires externally supplied **current** owner, bank root, source revision and source receipt. Stale roots cannot read the current bank; a saved blob itself is not authority. No deletion of actual user/native data: tests use disposable copies.

The final v2 snapshot uses deterministic first-use block ordering; omits redundant per-block hash bytes because full block hashes can be recomputed and the independently trusted logical root already commits to them. Both v1 and v2 reconstruct exactly the same logical root. The root refuses an altered block even if the outer checksum is recomputed. Source manifests remain separate from block storage.

Actual six Y268/Y272 captures: 6,816 real ticks, 840 trajectories, 300 independent source generations. 2,544 active event references → 2,112 distinct blocks (−16.98%); duplicate blocks were within individual sources, not across them. Synthetic shared-content tests additionally show deleting one source leaves the other intact.

| Representation | Whole-bank bytes including metadata | Whole-bank zlib-9 |
|---|---:|---:|
| Y275 per-trajectory archives, same full metadata | 3,216,504 | 2,158,791 |
| Shared bank v1, explicit block hashes | 2,588,272 | 2,179,831 |
| Shared bank v2, derived hashes | 2,520,678 (−21.64%) | 2,106,985 (−2.40%) |

Measured 1,744,896 original projected coordinates bitwise equal, 1,701,888 neighbor coordinates unchanged during sequential source revocation, all 300 sources revoked in copied banks with zero remaining frame references/blocks; 618 stale operations and six corrupted snapshots refused. Each source bank also tested one replacement of identical physical material under a fresh logical revision (no fabricated new observation). Three unit tests: shared block isolation, failed replacement with novel staged content rolls back, v1/v2 exact round trip and altered block with recomputed outer digest rejected. Whole-bank compression baseline groups all archives in the same stream rather than treating each independently. No throughput/E2E physiological acceleration claim; Python heap and raw-state data are excluded from serialized payload sizes.

[Implementation](bank.py), [actual measurements](results.json), [tests](test_bank.py). This is an exact detachable archive/read-maintenance candidate; no automatic deletion or native hook.
