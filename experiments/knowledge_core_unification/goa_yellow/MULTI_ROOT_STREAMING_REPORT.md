# Optional exact streaming canonical multi-root seal

## Motivation and exact mechanism
Existing interned multi-root envelope already has exact bounded incremental
digest, but first materializes the complete positional metadata tuple and
uses Python JSONEncoder.iterencode: one hash update per tiny emitted
fragment. Same current typed proof/selection/root/cue/source/role/guard
metadata, same actual current batch verification, no changed proof,
new authority, compression/summary, or stock Request.

Explicit new alternative implementation directly streams fixed v1 positional
schema from fresh qualified typed tables. Lazy nested arrays for large
inventories, C JSON encoder for bounded rows/groups, exact separators,
UTF-8 escapes and ordering, fixed 16KiB digest buffer and <=16KiB fragment
cap. Actual schema bounds on field lengths and small fixed row batch sizes
guarantee bounded row intermediates; explicit output cap checked before
append to digest buffer. Temporary row+buffer memory is separate from
tiny accepted output cap, not a hard full-object/process memory limit.
No sink callback or partial digest/authority returned. All root selections,
actual FactPins, law declarations, exact literal cue bytes, ordered guard/
premise receipt occurrences, uncertainty/alternatives unchanged.

Crucial accounting: same successful **legacy logical work** (canonical
UTF-8 bytes + exact *virtual* legacy Python iterencode yield count).
For array-only schema, each nonempty list contributes len+1 plus child
array yield counts; empty array contributes1. Batching physically fewer
hash calls does not pretend that original serialization quote vanished.
Successful old and stream work/cap receipts and typed envelope are
identical. On refusal, partial charged work may differ by bounded fragment
grouping; no partial typed output. Default existing public builder/verifier
unchanged; fixed lazy explicit build_streaming_multi_root_envelope /
verify_streaming_multi_root_envelope in separate optional module. Original
legacy verifier also accepts stream output only after same exact current
replay, and vice versa. A separate actual old build+verify fresh process
did not import streaming module. Original legacy 4/4 test recheck exact
all non-timing original current raw rows, old frozen source preserved.
No production runtime/GOA execution changes.

## Exact actual source-only tests
Current GY41 batch source0efeef695a23e70456f453a9ee6d44ed957f2013e40df16dc502073ff02460f5,
same as earlier envelope tests; actual pinned U16 HKB source. Ten fixed
actual panels (nine prior shared/disjoint/mixed + long shared2 tail140)
in each of two fresh processes. 4/4 tests twice, no skips. Independently
capture actual concatenated digest update bytes in test only and compare
literal bytes against full canonical legacy JSON; independently count
legacy iterencode yields. Exact old/new entire typed envelope equality,
same current replay and exact byte/work/cap boundaries on all10. All
semantic, wire, quote and control rows exact across processes. No native/
torch import in fresh process or source writes.

Across ten panels canonical payload308596 B and total seal logical work
359929 unchanged (earlier nine229209, added long130720). Actual physical
digest updates51333→24 with no changed canonical byte. New max digest buffer
<=16384, bounded fragment groups. Actual escaped UTF-8/control-label
metadata separate 300034B exact same literal wire/work300864,
max fragment13095B / digest buffer16381B, exact byte cap accepted,
smaller bound refused. No lossy metadata or output size reduction claim:
the optimization is memory and actual CPU of canonical serialization,
not changed transport bytes, logical work or proof.

## Actual memory and CPU (descriptive)
Python tracemalloc seal-only peak, three fresh trials median per panel,
preexisting typed envelope held outside trace. Not process RSS/native
heap. All10 lower seal peak, sum of per-panel median peaks661800→245657 B
(-62.88%, not concurrent aggregate heap), identical both runs. Examples:
- Single15,593→13,414 B;
- Overlap8 55,209→26,880;
- Overlap16 103,529→28,883;
- Disjoint8 105,447→31,009;
- Long shared2 /111693 canonical B: 213,849→39,852 B (-81.36%).

21 paired alternating process-CPU samples per seal panel, no tracemalloc or
independent byte capture in timed calls. 9/10 faster in both fresh runs.
Sum of per-panel medians21.778→13.068 ms and22.415→13.268 ms
(~40/41% descriptive). Retain tiny mixed-unknown negative:
0.335→0.338ms and0.392→0.394ms; no universal speedup.

Whole actual existing-current-batch envelope build and independent current
verify (including proof/selected metadata and seal) measured separately
3 traced trials and 11 paired alternating CPU repetitions each. All four
measured profiles preserve exact outputs/work; lower traced peak:
| Case | Legacy→stream build peak B | Legacy→stream verify peak B |
|---|---:|---:|
| single | 45741→43858 | 45973→43994 |
| overlap8 | 151805→124244 | 152021→124460 |
| overlap16 | 269837→196215 | 270053→196431 |
| disjoint8 | 301679→228497 | 301895→228713 |

First run whole process CPU medians build/verify ms:
single0.937→0.839 /1.090→0.892;
overlap8 6.059→4.815 /6.509→5.833;
overlap16 13.423→11.486 /15.168→12.441;
disjoint8 7.124→6.103 /8.228→7.223.
Repeat same directional improvement all four (all raw timing/peaks retained).
No production throughput/heap/ATP bound or default speed guarantee.
Prior multi-root *versus independent single-root* disjoint negative remains:
this is an implementation improvement relative to the same interned
multi-root envelope, not evidence that disjoint batch is best strategy.
Explicit optional streaming on same semantic contract worthwhile for large
selected metadata; no automatic mode routing.

## Refusals
Exact-byte and exact-work cap accepted; byte -1, byte1, work -1, work0
refuse atomically. Ordinary stale/foreign same-content local object and8
typed tamper controls refuse independently current requalification.
Actual larger overlap8 payload22217B: injected failure after real internal
first buffered digest update16373B, strictly less than whole payload; no
partial digest/envelope/authority returned. Exact budget sum on refusal.
All original root/guard/receipt/cue uses unaltered and no candidate/source/
clock/empirical/native/write/execution permission.

## Frozen artifacts
- Original v1 envelope source preserved as multi_root_witness_envelope_v1_frozen.py SHA0a317b5db722c879071c97d11aef78fecad896214d28fd26b322abe632aa41b8
- Shared builder internal optional fixed branch only, original public API unchanged: multi_root_witness_envelope.py SHA93ed30111ffcc1304ad18ee06fe4e4c464072a946328a2e8515f0c4d9548b94d
- Optional helper/API multi_root_streaming_seal.py SHA3133335b6021844981ba98059b9f70f873ff94be9620f0b61db2d925168e9232
- Actual tests test_multi_root_streaming_seal.py SHA1e5ce6f7fc43c75e86795af2e46f5ee61763f119d71d90dd1136ed3436865c3d
- First raw MULTI_ROOT_STREAMING_RESULTS.json SHA05e10388f7fb77c2122a2b4e8dc71862b3c7e01b2309354029d535c1b52d12d2
- Repeat raw MULTI_ROOT_STREAMING_REPEAT_RESULTS.json SHA2b01bdc35cdc87711d24438608f2dce5df75447b1a909537df7cc572a8a13a5c
- Legacy current recheck MULTI_ROOT_ENVELOPE_STREAMING_LEGACY_RECHECK.json SHA90b8f4fdbe277b351640d8915ae007ddae68efe8cb84a610a88d8ddf9f219e47

Qualified package source-only tests with GOA_HKB_ULTIMATE_CORE external
exact pinned U16 core; optional GOA_MULTI_ROOT_STREAMING_RESULTS output.
No branch writes or native/runtime/source producer changes.
