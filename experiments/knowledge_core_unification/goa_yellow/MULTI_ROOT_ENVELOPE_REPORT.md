# Explicit non-executing multi-root regular selected witness envelope

## Actual source and motivation
Current multi_root_regular.py baseline SHA256
edc7d9069da060ae1c1ca50e0dd2b4ce1ef734a8a2bac6ff54bc06aa8a0df05c;
newer actual current source with optional demand-mask/slot-signature capture
0efeef695a23e70456f453a9ee6d44ed957f2013e40df16dc502073ff02460f5.
Four actual pinned HKB tests pass twice on baseline and once on newer
source; all non-timing rows identical across both exact batch sources and
three fresh processes. No capture request on transport path; actual default
verification work unchanged. Dependent regular/proof/catalog/local guard/
native-boundary source bytes unchanged across these two tested snapshots.
No native imports in isolated source-only actual tests, no HKB write.

Existing `export_multi_root_view(result,root)` projects every root's full
RegularResult by scanning all grouped links; existing recursive_envelope
then independently verifies that full current root and expands its selected
witness. A legitimate current multi-root proof therefore lacks a
multi-root non-executing transport without repeated full projections.

## New bounded mechanism
Distinct opt-in MultiRootWitnessEnvelope, not Request/DAGEnvelope/
RecursiveEnvelope or a native role lease. Exact ordered RootSelection
for every explicit batch root; each nonempty root explicitly selects an
available output, retains *all* observed/conditional alternatives with
ranks and missing guards. Unknown may carry None only if current complete
root has no values; unknown root has no witness/receipt/root node. All
unknown refuses selected-witness envelope. Each root supplies exact
existing 512-byte 64D cue packet; same literal bytes interned, no inferred
root/identity/geometry/zone.

One independent actual current full verify_multi_root_regular;
current known exact Map-object fence and owner/scope/content/catalog
pins. Build shared ProductState→masked link-group-index list without
expanding full root-state incidence or *any* per-root RegularResult.
For explicit selected root/target, independently check exact acceptance
group mask, follow unique root-bit parent groups and decreasing depth
from terminal to exact requested root. Check actual observed current
Fact/Role type, current role/domain/target, exact positive FactPin
source/group/current generation/scope version and ordered receipts;
independently construct ordered declared Law prefix/recursive tail,
observed guard, endpoint and exact rank. No law empirically qualified.
Intern exact distinct observed FactPin by actual ID, source/role metadata,
exact declaration including fit groups/scope versions, identical
bottom-up typed witness subtree and literal cue. No similarity-based
merging. Each root retains separate selected proof and terminal-to-root
group refs. Every ordered per-root receipt occurrence retained as
(ordinal,kind,node,receipt ordinal,fact index); full logical path
reconstructible from exact rooted child/guard order, without duplicating
quadratic path strings. Repeated same-group uses and separate actual IDs
remain, never empirical independence or physical chronology.

Separate explicit caps on roots, grouped input, shared nodes, actual
receipt inventory, total occurrences, alternatives, missing guards,
selected path length, declaration metadata, exact emitted positional
metadata bytes. Pooled independent current verification work, actual
selected index/export work, bounded incremental seal bytes; unknown
verifier failure charges full grant when no receipt. Local one-call
immutable string identity caching avoids repeated UTF8 text scans;
objects strongly held for that call, no knowledge/authority cache.
Canonical seal covers exact typed selected metadata only, not full
compact proof or a source credential. Public verifier independently
caps exact constructed shell/types/flags and references, then reissues
all current selected metadata and compares exact envelope under separately
charged comparison quote. Local Map identity not external monotonic
owner/cut/clock authentication. No stock Request conversion, candidate
source, physical clock, native cut, empirical law/support, acquisition
association, execution or write authority. All flags false.

## Actual controlled comparison
Nine fixed fresh authored actual HKB Map panels: single, overlapping shared
tail 2/4/8/16 roots, overlap8 distinct cues, disjoint4/8, mixed
observed/conditional/unknown. 55 explicit roots,54 selected witnesses and
one exact documented unknown root; same actual current batch and declared
rule scope. Strong existing baseline A: actual export_multi_root_view
per root + existing current recursive_envelope (unknown independently
verified and diagnostic metadata only). Independent baseline B: actual
separate single-root regular_recursive + current recursive_envelope
(no duplicate pre-verification; unknown verify_regular separately).

All54 exact selected ordered leaf paths/FactPins/role/source/ranks/
guarded law occurrences, root statuses, alternative status/rank sets and
missing guards match BOTH strong controls. Independent traversal checks
new per-root ordered receipt refs against reconstructed full paths; no
root conflation. All1396 actual logical leaf uses retained.

| Across nine panels | Separate root envelopes | Shared envelope |
|---|---:|---:|
| Canonical full typed JSON bytes (same serializer, cue bytes hex, exact full envelope metadata) | 1239139 | 433847 |
| Nodes | 2522 | 736 |
| Distinct actual receipt rows summed across roots | 1396 | 390 |
| Ordered actual receipt occurrences | 1396 | 1396 |

Full JSON storage -65.0%, nodes -70.8%, actual receipt rows -72.1%.
Single root almost no byte benefit (11192→11175); overlap8
207766→53692 bytes, 424→81 nodes, 240→44 fact rows; overlap16
525294→102493 bytes, 1104→129 nodes, 608→68 fact rows. Disjoint8
130770→116744 bytes, same264 nodes and136 actual facts, so no claimed
proof-subtree sharing there. Common vs distinct literal cues separate
overlap8 panels; full shared proof unchanged but 8 distinct cues cost
60881 vs53692. New positional seal payload196903 B total, separately
from full typed JSON; do not compare this smaller schema to unrelated
legacy seal input as if equal wire.

Actual existing per-root export reported work59836 (view projection5696,
independent verification30212, expansion23928); separate direct reported
81223 (root read27083, same independent verification30212, expansion23928).
These existing logical receipts **do not meter actual full-result and
seal JSON hashing**: per-root export hashes input595471+519202 bytes,
separate direct595324+519202 bytes (exact canonical hash reproduction).
New pooled bounded build work306788 includes current batch reverify10101,
one shared index908, selected typed export66570 and seal serialization
229209. Full exact current recheck529760 incl strict typed shape and
equality charges. Initial shared batch actual read10175 and verification10101
are separate from transport requalification. Actual batch shared current
verification10101 vs per-root30212; not claim end-to-end logical work
advantage across different accounted scopes. Old unmetered hash bytes
shown separately, not silently added as equivalent metered work.

## Actual time and retained negatives
9 paired alternating-order method-only samples in each of two fixtures,
three fresh processes; old timed methods perform actual view export/
direct read+existing envelope, no extra instrumentation serialization;
new existing-batch build includes its actual bounded seal. For new
end-to-end control also actual fresh certified shared batch + new envelope.
Median process CPU ms (latest batch source):
- Overlap8: existing verified batch new6.071 vs old export11.945;
  full shared cert+new6.879 vs old separate direct15.769.
- Disjoint8: new12.008 vs old export9.831; full shared cert+new17.474 vs
  old separate direct11.859 (worse).
Both earlier baseline-source fresh processes same direction (overlap
new4.632/4.825 vs export8.424/9.674; full5.936/6.041 vs direct10.853/11.317;
disjoint new6.646/6.723 vs export5.662/5.914; full9.818/10.108 vs
direct7.089/7.205). Shared storage/CPU benefit for overlapping roots,
**no disjoint/single latency recommendation**, no population or production
throughput/physical claim. Keep opt-in when transfer/storage or actual
shared proof warrants, not automatic default or native activation.

## Refusals
Five smaller build grants, exact build/recheck grant boundary, nine
explicit smaller width/byte caps plus separate aggregate missing-guard
cap; 6 invalid explicit selection/cue/order controls. 14 forged envelopes
including bool/int rank/ordinal, root swap, wrong cue, order/alternative/
group path tamper, actual source declaration/FactPin metadata and seal/
authority flags. Foreign/cold/ABA relative exact caller-world identity,
actual stale revision/fit, forged binding/root mask/incomplete alternative
batch, all unknown refuse, no partial. Actual same-content exposed Fact
subclass refuses before spoofed property read; actual declared fit metadata
retained but no empirical support; new valid exact cue changes metadata/
seal only and old envelope refuses. Separate actual unknown roots retain
two missing guards and smaller aggregate cap refuses. Stock Request
rejects this distinct type. No source/candidate/native Event identity.

## Frozen artifacts
- multi_root_witness_envelope.py SHA0a317b5db722c879071c97d11aef78fecad896214d28fd26b322abe632aa41b8
- test_multi_root_witness_envelope.py SHAcf7d5fdd2732c1b416ab53952caec71c5da557627e030272fe4686f13c03f1ba
- MULTI_ROOT_ENVELOPE_RESULTS.json SHA0771d9ef2ff677834d9fd3b2d42cec2f912638c2f5d7048d2476516251dd08ab
- MULTI_ROOT_ENVELOPE_REPEAT_RESULTS.json SHA79dfbabdbf9bce6bd1554be9b9e61ca900f033af33ca9f82859b3b92c75da06a
- MULTI_ROOT_ENVELOPE_CURRENT_RESULTS.json SHA9cdb01a97a2af8c69a34562d3e682e1f923af2b50af35393c3130531d6434c05

Run qualified package test with GOA_HKB_ULTIMATE_CORE exact external pinned
U16 source; optional GOA_MULTI_ROOT_ENVELOPE_RESULTS path writes raw results.
No branch writes or source/runtime modifications in this detached audit.

## Current GY41 default-vs-optional capture pin
Independently checked local commit e6eac60ba71f23b4b1b28b5bdccc9973c2cd8cdc
tree38b257a0b68db3d923c8a459a792b514b19cb0d4 has exact multi_root_regular.py
SHA0efeef695a23e70456f453a9ee6d44ed957f2013e40df16dc502073ff02460f5,
same as the newer tested source. Separate actual overlap8 fixture fresh
default verifier equals explicit both-capture-false result, work1113,
capture0/no mask or signature fields; optional both true actual83 demand
masks+83 signatures, capture1057 / total2170, independently current.
Envelope reports default verification1113 and independently replays exact
current semantic seal46a56a1d5f85baa6ba82d2fab6b1afada979accf02dbba5d81aabbd48052fdd2.
No default capture overhead assumed and no change to earlier raw artifacts.
Separate parity JSON SHA84e8a39da0006712232e3afcd3d171228ea1852f7df4ff4244dd63fe5ab4f3f3.
