# Y288 — exact source/page-local HKB dynamic gateway refresh

Y286 checks live HKB witness before issuing a dynamic M, but its full refresh independently decodes and fact-checks each active source. Reuse earlier Y258/Y260 page-local qualification principles for the detached dynamic gateway: fingerprint current owner/schema/binding layout, exact slot/page bytes and all active event variants, parsed annotations, anchor identities, source counts and witness pins. Re-read only changed signatures via the exact native HKB batch page read (Y224), then independent factual qualification. Unchanged signatures reuse previously verified proof only; old dynamic plans still invalidated by new current HKB generation. Missing slot/changed witness triggers exact requalification and revocation when appropriate. No external changed-key list, no new factual authority or runtime hook.

Hardening: no-op only when **both epoch and generation** match (the generation digest can remain identical through malicious rehash or unrelated epoch change). In addition to exact numeric values, full facet/level pairing and current factual-pin slot proof must match. Current owner/layout required. Tests construct an old page rehashed into current epoch after real witness revocation, and a slot with forged proof but unchanged signal/rehashed generation; both refuse the obsolete dynamic observation. No assumption that the page digest alone authenticates data. Two original Y286 and three new tests pass.

Actual three recreated Y272 HKB owners and audited physical receipts: same 72 admissions, unrelated revisions preserve 73,728 full predicted coordinates bitwise; both real witness removal and same-value revised pins revoke exactly the same 18 role entries; 45 stale cases refused, 147,456 changed predictions match direct refit (max5.21e−17). Across nine refreshes, full and dense-batch requalification checked 69 unique addresses total; signature-reuse checks 32 (−53.6%). Exact lifecycle result equal across all three implementations. Full read total .268s, strong batch-all .144s, incremental .086s on this run.

## Separate generated HKB source-shape fixture

Fresh generated factual owners, 128 and 512 source entities; tracked 96 and 384 independent address receipts; repeated synthetic projected transition shape for benchmark setup, not any new physical trajectory. Six same-value revision tests per size alternating registered and unrelated witnesses, exact root and predicted-array parity with both comparators.

| Owner sources / tracked initially | Full median refresh | Strong batch-all | Incremental | Address rechecks (sum over six) |
|---|---:|---:|---:|---:|
| 128 / 96 | 1.419 s | .135 s | .0232 s (5.80× vs batch) | 570→75 |
| 512 / 384 | 6.410 s | .551 s | .0488 s (11.29× vs batch) | 2298→75 (−96.7%) |

Comparators include exact factual qualification and current source root updates, same owner and same HKB generation; timing excludes initial acquisition, source mutation and stock HKB refresh. The incremental approach still inventories all tracked source addresses; this is not constant time, no whole-organism acceleration. Complete page/source receipts and dynamic M lineage preserved. Tests use disposable owner copies only.

[Measured native-archive and synthetic-scale parity](results.json), [optional gateway](incremental.py), [tests](test_incremental.py), [hardened base gateway](../y286/bridge.py).
