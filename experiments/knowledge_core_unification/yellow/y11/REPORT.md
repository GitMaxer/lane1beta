# Y11 — exact sparse current fact-slot qualification
Shared 5d6bd64 and 85c3a62 merged; source lineage/RFC17–19 and contextual ledger pilot preserved. Existing actual native FactSlotRegistry source pinned 93b2a5d…; no changes to source, native runtime, default, shared or main. Candidate compiles exact original _qualify with one loop replacement. Bucket inventory keyed by (context scope, context literal, exact cue key) for both roles. Every query first compares entire current structural observation snapshot (annotation ID, exact immutable observation object, source scope, context identity, giver/receiver keys). No stale cache if original observation inventory structurally changes; fresh current source proof and exact _valid remains for every candidate. Positive/negative/rival/group and independent source evidence digest untouched, order preserved. Native input role/source object gates unchanged. Public original qualify/current can be run in explicit optional disposable scope; no answer lookup, no partner geometry, no new authority. Registry/source current logic still checks current receipts and conflicting spans, provenance groups remain supplied assertions, not cryptographic source truth.

8/8 adversarial focused tests including exact status/slot/digest, inverse and unknown, rival positive and explicit negative then revoke, stale permit, revision, copied query, same-epoch structural replacement, nested/closed scope. Benchmark actual literal receipts + original FactSlotRegistry with synthetic distinct source observations, seven queries (three forward + three inverse + one unknown) ×3 alternating repeats, 105/105 exact original tuples. Actual profiler validates _valid calls on known slot (no guessed count).

| observations | actual stock / indexed validations | full seven-query median stock / index seconds | observed speedup |
|---:|---:|---:|---:|
|16|16/2|.00397/.000659|6.03x|
|64|64/2|.04032/.00168|24.02x|
|256|256/2|.60838/.00459|132.63x|
|512|512/2|2.52673/.01273|198.48x|
|1024|1024/2|10.7023/.01948|549.47x|

Narrow sparse fixture speed, not universal or whole organism. Original scans every observation and each literal Registry.current scans source occurrences, so the baseline becomes heavily superlinear. Candidate still scans structural observation inventory each call and selected-bucket current receipts. No asymptotic O(1) claim; worst-case popular slot validation count may remain large. Build times, raw trials and explicit conflict/revoke checks in benchmark.json. No concurrency/forged private mutable internals guarantee. Next measure dense source conflicts and exact source span conflict index separately before promoting scale.
