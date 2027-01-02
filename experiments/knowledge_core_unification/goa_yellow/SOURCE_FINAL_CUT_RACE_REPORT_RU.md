# Final external ledger/cut read race

Reproduced on current detached source_correlation/source_refresh/source_durability after native callback-cut pin fix, before this narrow patch. **5/5 adverse scenarios failed to refuse**: external callback honestly returned its previous read snapshot then advanced monotonic epoch (same exact HKB Map and native state) during the final reservation or commit ledger read; both correlation and refresh returned stale detached metadata. Durable final snapshot callback returned published snapshot and external fixture owner consumed immediately after that read; audit incorrectly returned publication_current. No execution granted, but status stale. These are deterministic simulated callback schedules, not a real race in deployed source producer.

Correction only:
- source_correlation.py, source_refresh.py: re-read exact externally current Map pointer/epoch/tick after final reservation and commit ledger reads and compare initial cut. Retain prior native clock-incarnation/capacity/revision pin recheck.
- source_durability.py: confirm exact current external durable ledger view again after first final read and local native recheck; reject advanced or consumed/revoked view. Recheck native pin after confirmation.

New test_source_final_cut_race.py independently exercises four source callback schedules and one durable consume-after-snapshot schedule. All 5 refuse after patch. **15/15 detached tests passed in 0.475s** across new tests, prior native callback races, source correlation, refresh, durability and archived owner collisions. 0 physical ticks, no HKB/native execution/writes.

Important boundary: extra read narrows reproducible observation windows; no finite sequence of reads guarantees safety against a final read followed by a later state change. Actual owner must enforce serialized atomic paused native/HKB/correlation cut through return/consumption, monotonic incarnation/epoch and truly durable linearizable ledger. A dishonest callback, unreported ABA or mutation after last verification cannot be solved in detached GOA; all production/execution/write flags remain false. No actual producer claimed and no stock edits.
