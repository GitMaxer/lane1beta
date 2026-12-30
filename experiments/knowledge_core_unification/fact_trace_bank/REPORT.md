# Source-qualified fact-native trace event capture, detached actual component

## Scope
Actual current pinned original native `DendriticPlateauMatrixReadout.register_episode_trace` and `episode_trace`/`episode_trace_status` semantics, separate from stable CA3 identity and contextual evidence index. No full Flat, A96, inference output masking, teacher-derived address, external fitted decoder, default activation, checkpoint/restore implementation or remote write. Arbitrary synthetic native registration payloads in tiny tests are fixture data only; the candidate has no direct "insert trace from answer/fact lookup" API.

Exact pinned public source SHA256 `readout.py` `0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519`; EdgeIndex `3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b`; actual Flat apical cue source `65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30`. Current EdgeIndex retains existing pinned native PilotScope/ReadLease. Sparse event sidecar is bounded 4,096 event cap, represented native max_pos≤512, default512 events/32,768 represented cells, max total cells≤1,048,576, global trace snapshot≤16MiB. No owner cloning, no complete runtime transaction; snapshot of only the actual native trace tensors touched by pinned original registration. CPU trace storage only. No trace serialization, compaction, eviction, arbitrary restore or claim broad performance.

## Writing contract and actual next seam

```
with bank.capture(owner, cue, lease, decision, annotation_id, event_id) as register:
    status = register(actual_native_row, actual_native_token_ids)
```

Owner/index/cue/lease must be current; actual issued row receipt and exact cue positive evidence require native support, and annotation ID must refer to this actual source cue (not a different source's fact evidence), no conflicting/refuted/unknown fact. Event ID is bound to the actual verified training event at integration. Capture scope exposes one-shot callback only; invokes exact original native `register_episode_trace(owner,row,payload)` once, with *the actual list consumed by original native writer*. Accept only strict integer list within cap; represented prefix validated using exact native `_checked_trace_ids`, native positional truncation preserved. Before write run exact native registration on detached trace-tensor clone; compare actual global status and all trace tensor bytes with native reference. Commit per-fact/event payload only after callback returns, source/index/owner bank same and success scope exits. Repeated event ID refused. Any missing/duplicate callback, wrong row, invalid payload, injected exception after native write or changed source/runtime pin restores original global trace arrays and object references; no sidecar commit. If external index/bank changed, quarantine this disposable trace bank, do not claim whole-owner rollback. No concurrency or arbitrary ABA/history proof; caller must use existing disposable owner execution scope.

The intended real integration is `native_pilot/scoped_writer.py` actual `trace(row, token_ids)` in its `batch_scope`: after matching `writes[i]` source/row and `actual_sources[i]` to actual native write lineage, qualify independent actual query source cue/context/operation slot (language agent current FactSlotRegistry permit), declare query-specific EdgeIndex Cue from **only observed cue and context literal receipts**, bind actual positive annotation to current issued native row candidate after write (if native support absent, abstain). Replace exactly `status=old_trace(row,token_ids)` with the one-shot callback above. This executes the same original native row registration once, not an extra registration. No use of response/teacher identifiers to select slot or row, no target-built trace; observed native payload is learning data only. Current native writer already checks matching actual write/trace index; actual integration must bind event identity and owner selected source decision from that exact invocation. Generic component cannot prove arbitrary caller callback is actual Flat training loop; tests exercise original actual tiny native Readout directly, not a genuine full-owner acquired fact.

Query-specific example: observed `(giver cue literal, context literal)` and relation `request_receiver` (or receiver/request_giver), schema roles `(giver,context)`, context axes `(operation,context)`, determinant `(0,1)`, cardinality `unknown`; no partner/target input absent from query. Independently qualified functional fact-slot permit must be checked before declaring/binding query and **again during each actual read/capture** via language agent's `FactSlotRegistry.current(permit,cue,context,operation)`; caller integration owns that gate. EdgeIndex source positivity is not verification of the full fact registry's independence/conflict status, and this prototype does not implement that duplicate qualifier. Denied/unknown/conflicting slot gets no fact-trace authority. Novel held inverse/operation with no observed actual native event cannot be synthesized from factual metadata, even if source role known. Cold source-only physical transport is a separate mechanism.

## Read contract

```
with bank.read_scope(owner, lease) as fr:
    ctx = fr.apical_context(cue, decision, actual_syntax_query,
                           prefix=actual_committed_prefix, pos=position)
```

Exact current source/registry/index snapshot, native owner/trace digest, native lease, event store epoch, single exact cue+decision object per read scope; source-specific selected row qualified again; existing native `lease.resolve_transformed` computes actual syntax query resonance against explicit row only. Filter current event observations by original exact cue/annotation; replay original native registration on detached one-row native trace representation using only captured actual event payloads. Same fact different actual trace becomes ambiguous; source revoke can remove conflicting event and recover unique from independently still-current captured evidence, even though row-level global trace stays ambiguous. No actual native capture → `missing`/`no_authority`, no fallback to global row trace, no external content. Explicit prefix must be committed actual free prefix, not future target; `prefix==trace[:pos]` and `pos<len(trace)` otherwise `no_authority`, no pole or cue. Unique result uses same shape as original native apical context (pole_idx,resonance,trace,trace_status), but execution_permitted remains false: actual native `_language_apical_cue` onset consumes stable CA3 pole, not next answer token; continuation consumes only predecessor already present in native prefix. Then existing physiology mixes cue before native Mesh, never direct raw token/logit injection. Future actual Flat wrapper must capture actual prefix/pos at `_language_token_components`, check external permit and issue current native source selection as before. No claim contextual trace alone repairs onset or learning.

## Actual focused tests

9/9 PASS 1.076s (one thread authorized CPU Torch environment). Actual `DendriticPlateauMatrixReadout` seed19, fixed64×64 fixture, true native scoped row and original trace methods. Tests:

1. Source-qualified north/south query slot same real CA3 row: original global native trace unique then ambiguous under two distinct synthetic observed registration payloads; both separately captured fact-native traces unique, actual global `ReadLease.apical_context` remains ambiguous. Matching actual continuation prefix accepted; wrong/exhausted prefix and far syntax resonance refused. No read mutation.
2. Extract exact Flat `_language_apical_cue` method via AST, actual existing stable CA3 pole same onset for both distinct fact-native traces, zero token lookup; continuation fixture get_vec64 sees only committed predecessor, never next stored target; wrong prefix invokes no cue. This is actual native method source on tiny fixture, not full physical cortical run.
3. Same-fact same observed payload remains unique; different actual source trace marks only that fact ambiguous, source partner/context revoke recovers still-current original evidence, global row remains ambiguous; all removed sources refuse.
4. Wrong row, missing invocation, duplicate callback, invalid negative token, injected post-native-write exception roll back exact original native trace bytes and tensor refs with zero captured events. Duplicate event ID refused after success.
5. Existing genuine global row trace with no captured fact event cannot supply fabricated fact trace; wrong source annotation denied.
6. Stale read scope after fact/global mutation, source registry revoke, altered native trace digest refused.
7. Explicit fact annotation conflict blocks read/capture and preserves native trace; cross-query reuse of read scope refused.
8. Bounded event/represented cells, empty actual native payload preserves `missing`, capacity refusal.
9. External source mutation after actual native callback triggers exact trace rollback and quarantine; no whole-owner state restoration claim.

Evidence is original native component behavior plus synthetic authorized source annotations, not actual language learning. No full Flat/A96, no hidden target-derived routing, no autonomous semantic discovery. Source literal/class/context/role annotation supplied and separately qualified. Actual external fact qualifier + actual writer/query integration remains pending.

Reproduce from unification root:

```
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$PWD/source/main:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index" \
<existing CPU torch Python> -m unittest discover -s fact_trace_bank -p test_trace_bank.py -q
```
