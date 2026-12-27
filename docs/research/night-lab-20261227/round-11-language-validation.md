# Round 11 — bounded packed native speech receipt validation

Exact source `faa4ace382e2586f7304dc8d6f8a7d608ce16875`; CPU synthetic actual 3×128 Integrated physical owner, torch 2.6.0. No G3, GPU, official trainer, learned checkpoint, new learning rules or changes to physical/event meaning. Ranking `2E+2I−C−2R` (0–5 per dimension).

Round06 installed necessary grounded receipt validation before the parent SLL mutates observation state. Its reference read back source range, finite values, and native metadata on separate per-frame scalar decisions. The new fast case packs a bounded, homogeneous chunk of **concrete actual ZoneEventFrame** receipts with exact same tensor signatures (dtype, shape, device). Per-frame non-tensor type, dimensions, identity, chemistry-clock and chronology checks remain; tensor predicates are jointly reduced in one decision per chunk. Active-zone masks transfer together. No persistent cache. Up to 16 frames and <=4 MiB packed input size per chunk; unusual, heterogeneous, sparse/subclass, unsupported or malformed cases use the original sequential validation and error ordering. Negative/out-of-range source gather indices are safely clamped only in the predicate; independent exact raw range check remains and rejects anomalies via reference. This does not turn a bad source into a valid event. The role trace real/finite/nonnegative predicate is likewise combined; shape/type and pooled finite guards retained. Numerical per-frame scatter, multiply and adaptive time-pooling operation order are unchanged, avoiding a GPU atomic/scatter order change. Missing ticks stay missing; no weakening of physical, same-tick source-owner or external destination-support gates.

## Exact whole-state parity and rejection

The existing Round06 native fixed-carrier VSA witness independently run on the detached exact base and candidate is byte-identical JSON at SHA `a794734bff4ff8b216f6e9f6e82e4ba43555b3aeedcd032944cf8c636032eefe`, three actual physical anchors, 120 ticks per version, whole raw runtime state hashes, fields/features/logits, role-trace arms and exact rollback. No excluded hash fields. Validation fast-path tests enforce that valid homogeneous actual receipts take packed path; malformed rows compare exact exception with reference (including out-of-range index, chronology across chunk boundary, inactive afferent, NaN weights, invalid proposal, negative activity, fractional raster, overflowing pooled result). Valid heterogeneous proposal-presence receipts explicitly fall back, noncontiguous dense native afferents preserve exact arithmetic. Old Round06 admission suite exercised as regression.

## Benchmark protocol

`PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round11_speech_validation.py`

Generate actual native physical windows at each dwell on the disposable owner; only receipt validation/pooling and actual `CoincidenceLanguageLoop.predict` are timed, **not** physical tick execution. Restore identical raw owner anchor before each arm, warm up, alternate reference/packed ordering, record all per-repetition times and median ratios. Reference keeps the exact old `grounded_zone_trace` body; actual prediction swaps only that function on a fixed onset physical receipt, no training or new credit, with raw whole-state SHA, feature and score equality checked across repetitions. This is operation-level CPU evidence; no measured T4 latency, full-organism speedup or GPU memory claim; reduced potential host scalar decisions follow from implementation, not GPU benchmarks.

## Measured result — score 12 (E5 I3 C2 R1)

One torch CPU thread, four alternating repetitions × five calls per repetition (abbreviated from default due concurrent lab load). Median per call, milliseconds:

| Physical dwell | Validation + pooling reference → packed | Speed ratio | Actual native predict reference → packed | Speed ratio |
|---:|---:|---:|---:|---:|
| 3 | 3.009 → 1.303 | 2.31× | 3.963 → 3.000 | 1.32× |
| 6 | 3.766 → 1.371 | 2.75× | 5.147 → 2.653 | 1.94× |
| 17 | 5.901 → 2.417 | 2.44× | 8.148 → 3.863 | 2.11× |

Concurrent lab timing is noisy (full measurements include a 34.10 ms native-reference outlier at 3 ticks), so these are short paired median CPU measurements, not guaranteed performance numbers. Both validation and native fixed-receipt predict medians improved at all three geometries tested. `grounded_zone_trace` uses packed path for homogeneous windows of at least three frames; short and legacy paths remain reference. Whole raw state and output digests equal after every timed batch and restored anchor exactly at each geometry. [Benchmark raw evidence](round-11-language-benchmark.json), SHA256 `72a045ec0b293170fc72267489da41860292698934258402f4ecddab9d6403d6`. [Independent detached whole VSA experiment](round-11-language-speech-parity.json), SHA256 `a794734bff4ff8b216f6e9f6e82e4ba43555b3aeedcd032944cf8c636032eefe`.

Dedicated `tests/test_nightlab_11_speech_packed.py` **13/13 passed**; existing Round06 native speech receipt suite **20/20 passed**. No weakened malformed-evidence gate, no GPU performance claim, no full-dwell clock benchmark. Packed input allocations bounded but transient predicate workspaces add memory; peak memory not measured.
