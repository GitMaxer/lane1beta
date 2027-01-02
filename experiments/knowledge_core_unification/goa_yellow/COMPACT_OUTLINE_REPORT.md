# Compact lossless transitive witness outline (explicit opt-in)

## Motivation and scope
The existing v1 non-executing nonlinear SCC outline independently replays the
current complete compact closure, expands an explicitly selected value and
independently verifies its selected witness. It then exports verbose exact
metadata. The new v2 is a separate optional transport type for the **same**
logical result; no source-identity or stock Request conversion. Existing v1
public signature and returned fields/work/seals remain exactly unchanged
(5/5 original tests, exact prior result JSON). No public default change,
external provider, HKB write, geometry, RACR/ASAP/plasticity, or native import.

## Mechanism
Share the exact current qualification/typed semantic collection in the v1
builder. A private fixed branch invokes the new encoder instead of ever
serializing or hashing the verbose JSON. The compact wire consists of explicit
version magic, the literal existing 512 cue bytes, then bounded positional
JSON with an exact interned text table (roles, source groups, scope/version,
IDs, declaration text), distinct actual FactPin rows, ranked nodes and
ordered logical receipt-reference occurrences, all alternatives/missing
guards, and a distinct declared-law metadata table with per-node rank and
declaration indices. Repeated leaf receipts remain repeated ordered uses;
same source group is not independent support. Exact source type/domain/target,
role, owner/content/scope/fit metadata and source group retained.

Independent bounded decoder uses fixed field schemas, no arbitrary object
deserialization. Rejects duplicate/unused/out-of-order table entries, wrong
types/indices, missing/duplicate facts/laws/occurrences, invalid typed chains,
guard references, ranks, root and ordered traversal. Raw bytes capped before
parse; exact accepted emitted bytes capped incrementally before append/hash.
Semantic payload is diagnostic only and never a source credential.
Current verifier independently decodes and then reissues the exact current
qualified result with the same explicit selected value and current known
Map-object fence. Compares every independently decoded semantic field with
fresh current source payload (no common-encoder omission accepted), then
requires exact canonical wire bytes, seal, work fields and false authority
flags. Local one-call immutable string-object-pair equality memo only skips
repeated *previously compared* exact strings, both payloads remain strongly
held; no retained authority/content cache. Logical work includes actual
closure/expanded/independent replay, encode, bounded decode and direct
semantic comparison plus canonical byte equality. Conservative logical
character/reference/chunk units, not bytes of heap, CPU or ATP upper bound.
String comparison work can vary with source-object sharing; exact two
separate test processes reproduced all non-timing rows for pinned source.

Both v1 and v2 transport byte counts cover the same canonical semantic
metadata (flags/work receipts are separate fixed typed envelope fields).
The original complete compact result inventory cap is applied at actual
current build/reissue; the detached decoder cannot infer untransported full
compact proof inventory. No native clock/cut/source/page/actual selected
lane, no empirical law/HKB support, no authority or execution/write.

## Fixed actual source-only controlled panel
Actual pinned U16 HKB Map / guarded proof source e1b35ead...; 20 of 20
prechosen selected targets over 10 actual fixture worlds (single observed,
single conditional, typed guarded, nonempty root cycle incl direct observed
alternative, repeated same-group, branch+cycle, chains6/12/24/40). Multiple
targets are separate selections on same current closure, not a purported
shared-root envelope. Equal actual proof/outline caps and explicit
1,000,000 logical work grant per call. All 20 v1/v2 exact decoded semantic
canonical payload lengths and SHA seals agree, as do exact closure, expansion
and selected-verification receipts. No omissions/partial output.

| Metric summed over 20 paired selected cases | v1 | v2 | reduction | paired wins |
|---|---:|---:|---:|---:|
| Canonical transport bytes | 385468 | 76885 | 80.05% | 20/20 |
| Build logical work (all phases) | 627031 | 290796 | 53.62% | 20/20 |
| Export work (same underlying current qualification) | 599151 | 262916 | 56.12% | 20/20 |
| Full current verification incl independent decode & semantic replay | 1013779 | 566991 | 44.07% | 17/20 |

Three small verification regressions must remain visible: single observed
6512→7100, single conditional8227→8462 and direct observed root-cycle
alternative7523→8024. Bytes and build work improve for all three as well.
Example typed guarded selected x3: same six ordered actual FactPins, 17 nodes,
all four alternatives and 11 law occurrences over five declarations.
8866→2460B; build14258→7698 (export13302→6742);
full recheck23188→16471 including decode3719, semantic comparison2530.
Chain40 selected x39: 39 exact leaf facts/occurrences, 231 nodes and 192
law occurrences over four exact declarations. 98425→16128B;
build159051→67145; full verification257540→124190 (decode26883,
semantic compare13970), same selected and all 39 alternatives.
UTF-8/escaped actual source group and fit declaration control separately
8545→2124B, exact semantic SHA parity; compact passes exact 2124B cap
where v1 refuses, stale actual fit revision refuses.

## Time, limits and negative results
Paired alternating invocation order, 21 repeated samples each for two
fixtures, descriptive only. Median process CPU first run:
- typed: build1.409→1.318ms, verify1.384→1.822ms;
- chain24: build9.586→7.518ms, verify9.633→12.005ms.
Second fresh process same direction: typed build1.788→1.682ms,
verify1.839→2.489ms; chain24 build9.424→7.367ms,
verify8.121→10.542ms. Wall time likewise reported in raw files. Not a
full execution speedup: stronger independent decode and semantic replay
actually makes CPU recheck slower on these two samples despite fewer logical
metadata units. Choose compact explicitly for transfer/storage/large
logical metadata budgets, not lowest-latency small verification or default.

5/5 actual compact unit tests / 5/5 repeat (no skips). Fifteen malformed
wire inventory/reference/order/type controls rejected at decode and replay;
four internally consistent but wrong owner/source/valid512-byte cue/
noncanonical whitespace controls refused by actual current replay. Wrong
seal, strict false authority field types (including integer zero masquerade),
stale content, cold and same-content ABA clone relative to caller-known
object, unsupported selected values and forged binding refused. Five smaller
build caps, three smaller decode grants, exact build/decode/verify cap
boundary and eight explicit width/byte controls; no partial outline.
Actual qualified finite aggregate and unknown root refused, old stock
Request rejects compact type. No physical computation or execution authority.

## Exact artifact pins
- original v1 source frozen separately: baa3063bbd5c10e136229ea8ec0dc0aa15dbf5e8856a9e1ca29bc2fbd13044e1
- shared internal v1 builder / unchanged public API: bae7d5d1d25cc0e1c67214689c0a4da591d4f9df9fc068494a20b53b918f3cd8
- compact module: fd4bde1415023d2b056e984b6cd18b9dcc6833ef28d4fb3503f75a4996d6ce96
- tests: 480ee0411bec3962cd93c1d36b18031ded92225de712f09783ac887b7ac815ce
- first exact raw JSON: c5f08d6c6361aa36b31e8a5505e39f9b27f732b2943e7f6ef7f4d92f69367096
- repeat exact raw JSON: 06b43f62ef58f45defae746bd1e8ad6882b2e00f9909d3ce6d71999a3fe94b1f
- original v1 guarded baseline recheck JSON unchanged: bd6b4ec397ef780d247bd93d420feacbb9e975e01db0bcfd9ccc70c910f6460c
- actual guarded proof source: e1b35eadb912e8556988aa31d275d0bcecdc855945f7b275acfeda51218954d2

Run qualified package `test_compact_transitive_outline.py` with
GOA_HKB_ULTIMATE_CORE pointing to actual pinned U16 core; optional
GOA_COMPACT_OUTLINE_RESULTS writes raw archive. No external source needs
vendoring. No runtime source, native branch, or default adapter changed.
