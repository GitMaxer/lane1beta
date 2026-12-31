# Y277 — path-local source commitment, optional exact bank integration

Motivation: [persistent linked data structures, Driscoll et al. (1989)](https://doi.org/10.1016/0022-0000(89)90034-2), [efficient sparse Merkle membership/nonmembership proofs](https://eprint.iacr.org/2016/683), and content-addressed source banks Y276. We use a compressed binary Patricia trie keyed by domain-separated SHA-256 source identifier, with immutable path-copied nodes. Canonical sorted recursive partition independently checks the root. Leaf commits to full source manifest, including lineage, active state, physical link hashes and receipts. Owner/encoder scope is bound separately. A current proof can compute a new root for one existing logical source without reading any other manifest; this does not authorize revision. Current source revision and root are separately enforced by the bank. Historical proof only belongs to its old root. Membership of a tombstone is not active-source permission.

**Actual native archive integration:** explicit optional patricia-v1 commitment added to Y276 Bank; flat-v1 remains default and byte-compatible. Both verify independent owner/encoder/current root on snapshot load. Real six native captures, 300 actual source manifests, 300 exact path-local revocation arithmetic checks vs independently rebuilt trie plus 294 neighbor and 60 absent proofs; 300 stale proofs refused. In the integrated bank, 600 actual-manifest replacement/revocation operations verified vs flat bank plus independent rebuild, all 600 old proofs stale, 1,744,896 original projected coordinates bitwise equal. No actual user/native data deleted: disposable archives only. Logical source revisions tested by replacing exact existing receipts, not acquiring invented facts.

## Explicit replicated scalability fixture (not new native observations)

| Sources | Flat reseal | Patricia path update | Proof-only update | Max newly allocated nodes |
|---:|---:|---:|---:|---:|
| 1,024 | 10.307 ms | 0.0345 ms (299×) | 0.0630 ms | 13 |
| 4,096 | 44.479 ms | 0.0469 ms (947×) | 0.0901 ms | 15 |
| 16,384 | 186.156 ms | 0.0587 ms (3170×) | 0.1051 ms | 18 |
| 32,768 | 392.664 ms | 0.0586 ms (6701×) | 0.1089 ms | 18 |

Component-only comparison against original Y276 full canonical manifest hash; path update includes changed-value hashing, 12 operations per level. 32,768 entries replicate actual source manifest shapes under synthetic keys; not independently witnessed knowledge. Rebuild parity exact after update batch.

## Integrated complete detached-bank operations

| Synthetic source count | Replacement flat → indexed | Revocation flat → indexed |
|---:|---:|---:|
| 1,024 | 5.388 → 0.146 ms (36.9×) | 5.310 → 0.060 ms (88.6×) |
| 4,096 | 26.056 → 0.424 ms (61.4×) | 25.116 → 0.167 ms (150.2×) |
| 16,384 | 99.621 → 0.501 ms (198.9×) | 103.527 → 0.274 ms (377.7×) |
| 32,768 | 202.365 → 0.622 ms (325.5×) | 201.171 → 0.395 ms (508.7×) |

This second comparison times the same Bank.replace and Bank.revoke operations: record validation, refcount staging, dictionary copy and root publication; six operations of each type per size. The synthetic identities share exact same archived source payload, intentionally isolates manifest scaling. No native tick/runtime speed claim, no distributed persistence claim, no automatic source revocation or live memory hook. Actual full source paths at most nine new nodes; scaled max18. Snapshot load still reconstructs whole trie; source mutations remain local only in commitment, dictionary copy remains O(n). Distinct proof root version, not same digest as flat root.

[Component measurements](results.json), [integrated bank measurements](indexed_results.json), [trie](trie.py), [integration](../y276/bank.py), [tests](test_trie.py), [integration test](test_indexed.py).
