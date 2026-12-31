# P158 — Durable local CAS publication: qualified prototype

Independent fresh actual source fixtures, trusted temporary Linux directory only. Lock serializes current pin comparison and operation replay. Content-addressed immutable blobs fsynced before atomic head replacement; directory fsync. No user files or raw source blobs published.

| Seed | Concurrent writers succeeded | Race winner | Retained immutable blobs | Exact read comparisons |
|---|---:|---:|---:|---:|
|10669|1/2|0|4|432|
|10671|1/2|1|4|432|

Both seeds: exactly one writer wins same current pin; stale read and stale lane retry fail. Explicit refreshed operation succeeds. Injected failure after durable blob before head leaves prior head intact, cold restart exact, deterministic retry yields existing identical blob; all four historical immutable blobs exact. Fault injection is not a real power-loss test; no distributed FS, adversarial disk or cross-host claim. No neural ticks/runtime default.
