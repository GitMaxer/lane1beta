# V2 architect verification
Local Torch-free validation: 82 tests, 12 pinned production source snapshots.
One initial run had 79/80 passes and a timeout in the historical abrupt-child
SQLite test due to an unrelated environment startup hook. Rerunning with that
local spreadsheet warmup disabled passed the entire suite; no laboratory
test timeout or model limiter changed. Subsequent 82-test suite passed.
Archive rescore of V1 slot 048: exact 3/4, first 3/4, fresh 16/16,
max feature error 1.3009615962289445e-7, logit error 2.384185791015625e-7.
New state interventions, component seed isolation, BPE tokenization of new
corpus and Windows Job Object execution require actual Codex preflight.
No live Torch runs in the architect environment, no production mutation.
