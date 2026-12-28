# CAM LXXXV: closed same-snapshot native version query batch

## Mechanism
Previous exact metadata and compiled native graph/candidate optimizations (XLVIII/LXV/LXXVI) show that repeated full-bank digest validation may dominate the native retrieval arithmetic. Add an explicit closed sequential disposable function that validates source pin, exact quiescent complete runtime owner and bank at boundaries, resolves the same resident eligibility context once, invokes existing native DHT direct and PPR query functions in a bounded list, returns nothing to a consumer until scope exit and second complete owner/source validation. Compare two modes under identical outer owner checks: per-query full bank digest vs deferred boundary-only checks. No external callback, Life tick or writable context exposed inside. No ordinary default path bypass: only the exact explicit same-scope owner in the closed function may defer. Not concurrent ABA-safe or proof of immutability when arbitrary writers run.

[SQLite read snapshot isolation](https://sqlite.org/isolation.html), [PostgreSQL MVCC](https://www.postgresql.org/docs/18/mvcc-intro.html) and [Linux sequence counters](https://docs.kernel.org/locking/seqlock.html) require actual coordination of writer and reader lifetimes, not just before/after hashes; Linux notes pointer invalidation limitations. This research is a narrower sequential snapshot benchmark, not an implemented MVCC or seqlock. [Window-filtered ANN](https://proceedings.mlr.press/v235/engels24a.html) and [FANNS system design](https://arxiv.org/abs/2602.11443) address native search/filter planning; here no ranking or candidate logic is changed.

## Actual independent audit
Fresh seeds787/797/809 ×8/32/64 resident native stores, 312 real observed stores and1,872 actual training ticks. 57 distinct closed batch contexts/lengths, 699 specified native direct/PPR query pairs, four repeats per mode (5,592 actual timed native query pairs across per-query/deferred); an additional 699 ordinary separately scoped native pairs as semantics oracle after timing. Exact decision/direct/PPR/receipt parity, exact complete owner rollback, and all actual returned sources remain eligible across all batches. Actual repeated bank checks (including two per batch boundary per mode) per-query6,048 vs deferred456, −92.46%; both modes still perform complete runtime/source checks. This counts bank validations only, not all hash work.

Median across fixtures/key contexts of four-repeat median complete batch latency, including outer checks. Ratio is median paired per-query/deferred, not ratio of medians. Alternated AB/BA timing in isolated single-thread CPU process before heavy gates. No CUDA.

| resident load | query pairs per batch | per-query ms | deferred ms | paired speed ratio |
|---:|---:|---:|---:|---:|
|8|1|147.70|144.53|1.006×|
|8|4|158.17|147.64|1.063×|
|8|16|195.86|147.31|1.330×|
|32|1|304.38|285.91|1.076×|
|32|4|344.35|295.66|1.172×|
|32|16|498.72|290.34|1.733×|
|32|32|696.96|295.01|2.360×|
|64|1|470.69|453.35|1.064×|
|64|4|548.22|440.90|1.234×|
|64|16|900.88|447.91|1.983×|
|64|32|1,298.26|454.42|2.839×|

This measures end-to-end closed *versioned* batch comparator, not speedup over ordinary unversioned native PPR, not live query latency across changing contexts, not general concurrency safety. Small batch boundary costs remain very large; per-query1 minor timing variation. Controlled same-snapshot batch is promising for explicit bounded offline repeated queries at larger resident load, no ordinary default optimization. Need actual immutable ownership/writer sequencing and adversarial concurrent mutation review before any live adoption.

Source pin605dc158000a23b5b0735022e418709b915a2643dbf70a6c23c78c6c2918732d; [raw gzip](cam_phase85_closed_version_batch_2026-12-28.json.gz) SHA e77a4318b4e5163dc2744f935f103feffab73336dd4366612adfdde0deab9d07; [independent audit](cam_phase85_closed_version_batch_audit_2026-12-28.json) SHA 49a87e84af03005843e9cf6b3901084cbf66248ad545546c91569ab7dd2133d1.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,422 passed, 8 skipped, 15 subtests (424.67 s). Separate NightLab/native generation selection: 1,007 passed (88.44 s), not additive.
