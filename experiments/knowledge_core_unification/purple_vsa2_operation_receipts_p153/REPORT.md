# P153 — Transactional operation receipts: qualified boundary

Two fresh actual BPE fixtures. Replay bounded typed lane operations with exact snapshot, lane digest, prior revision and native write/revoke APIs. No arbitrary replacement of current lane or grammar. All changes remain isolated until independent source validation passes.

| Seed | Exact Candidate parity checks | Denials with original state retained |
|---|---:|---:|
|10631|584|8|
|10637|584|8|

Both seeds pass. All 16 denials include stale snapshot/lane, retired alias/sense, duplicate source after otherwise valid multi-lane operations, mid-transaction stale lane, empty transaction and revision rollback. Valid atomic 4-operation lexical/sense append adds a source candidate; conflict removes only that candidate, revoke restores it. No factual or execution authority, no native ticks, no default activation. A future real concurrent store must use a CAS at publication; immutable snapshots alone do not serialize concurrent writers.
