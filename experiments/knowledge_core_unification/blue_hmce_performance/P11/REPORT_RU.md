# P11 — independent V14 integrated stock-only safety probe, actual seed3677

**Terminal COMPLETE_STOCK_PARITY_WITH_EXPLICIT_OCCURRENCE_QUALIFICATION.** Один новый native CPU 4×256 owner, четыре arm по 8 одинаковым held source prompts, 32 реальных free-read, 128 actual physical eval ticks, 64 native 50,257 FP32 score arrays/64 eventful decisions, 1632 independently rehashed tensor payloads. Raw 21,094,058 bytes /37 полных записей, SHA256 bbd9e901b6cf7c341d38cd7392d043125983745f7989b99484aa24829839c08d. 0 teacher targets/updates, никакой тренировки, GPU или efficacy claim. Проверены все51 frozen protocol/source pins в V14_STOCK_SOURCE_PINS_FROZEN.json. Независимый аудит не создаёт organism.

## Actual full-vocab/physical stock parity

| Arm | Native panels | Free ticks | Actual full score arrays | Raw exact vs bare | Exact после единственного разрешённого caller exception |
|---|---:|---:|---:|---:|---:|
| Bare stock |8|32|16|reference|reference|
| V14 default |8|32|16|8/8|8/8|
| V14 observe |8|32|16|6/8|8/8|
| V14 locked preserve/residual/packed-detached request |8|32|16|6/8|8/8|

20/24 comparative panels byte-exact raw actual/rank/receipt/event. Остальные четыре chronology panels имеют ровно по6 различий **только** preregistered stimulus_vector caller instrumentation (24 events total), monitor caller vec; всех остальных полей, actual selected/prep/physical input, Mesh/router/spike/read, full score, vocabulary order, native commit, output, EOS, recovery policy parity точная. Никакой иной нормализации, все raw и normalized signatures independently verified. 64/64 full-vocab score raw SHA and native argmax verified, typed digest actual decoder read equals native rank feature, physical tick/window sequence and raw EOS/response surface join exact; target=None across every native rank. Это не measure правильности ответа, потому что нет target.

## Actual stock occurrence delivery vs unsupported source authority

Полная независимая реконструкция GPT2 BPE по pinned public vocab/merges для всех56 зарегистрированных источников (48 distinct literal FIT/CAL enrollment +8 held), full source text/decoded pieces/digest exact. Source inventory SHA dbb4369241f19a8499041c49a5ad85d4e6256a5dcf42959ff8b9e137a7722f79; source occurrence SHA 91426d6dc3c4b9af73ef9fc95e8eb17825def0c926b09fc115c3a4c570886af3. Оба строковых хэша совпадали во всех закрытых arms.

| Control | Actual complete V11 delivered occurrence | Cap-only physical proof without occurrence authority |
|---|---:|---:|
| Default stock |0/8|8/8 (off-policy)|
| Observe |6/8|2/8 (chronology)|
| Locked request |6/8|2/8 (chronology)|

12 complete actual receipt: в обоих monitor arms 4 known, unknown_ref и unknown_grammar. Это фактическая поставка **неизменённых stock occurrence IDs/sites**, не доказательство корректной семантики. Independently exact three delivered fallback-sdr, fallback-stimulus, primary-clause filter sites/IDs; G8 plan digest, delivery digest, actual cap stimulus/SDR/pole/selected q hash, raw source occurrence and physical ticks. Supported source-only DirectionV7 sidecar raw geometry/unit/anchor bytes independently rederived on the frozen source FIT/CAL enrollment. Property residual not auto mixed; native transport disabled_or_stock digest exactly unchanged, no actual weights, no native output/training authority, observation_disabled.

Unknown_ref receipt remains source_status unknown_ref, R14 reason missing_source_authority:unknown_ref. Unknown grammar remains source_status unknown_grammar, R14 reason missing_literal_type_witness. В обоих случаях физическое получение данных не создаёт известность или право ответить. Uncertainty/calibration probability hypotheses null, output/deterministic/native transport authority false in every native panel.

4 chronology observations do **not** qualify as V11 occurrence authority. Actual whole and separate event/event/query BPE, 3 actual cleanup q/SDR/selected-pole/row joins и stock decoder q verified. Two chronological event objects remain native object_authority false, with missing protected chronology witness and explicit refusal: native selection not two exact distinct chronological source-event objects. No sequence transition or packed chronology activation; no conversion of diagnostic clause labels into actual native routing.

## Lease and state safety

Actual owner/W/tick/update/provider equality after every read and terminal; no native source transforms, native W not changed during read. The capture_before / live_after owner hashes witness in-evaluation intermediate state, not persistent changes; exact final rollback to initial owner after read. Three independent complete ledger chains with exact receipt hash/previous/index/byte-count; each has all56 source_registered, source-only enrollment, actual immutable occurrence preflight, 8 actual source receipt and 8 R14 rows, explicit native CAL/packed chronology refusal, exact owner_begin/owner_end and idle scope. Five refusal checks per arm reported by pinned runner: unregistered source, registry live write, reentrant owner, stale lease, foreign uninitialized Flat shell. No second organism allocated. Actual ledger append-only by design (trace receipt not rolled back), but immutable source registry and occurrence digests unchanged; no claim that the growing observational ledger itself is identical to empty. Hook/quiescent/evaluation-depth exact checks are in pinned native harness; raw does not serialize callable object identities at every pre/post boundary, so P11 verifies their asserted terminal outcome and exact actual owner receipts, not an independent full hook identity reconstruction.

Locked requested preserve/residual/packed-detached V7 sources effective v11_stock_monitor_filter_unqualified, chronology_observe only for chrono; all source-filter/passive-writer/active-credit and all reserved gates remain hard closed. Actual stock parity is a positive **mechanical safety/observation-only** result; no promotion of active source filter, causal geometry, native learning/transition, G12/G14 or production integration efficacy.

## Reproduction

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    python3 audit_v14_stock.py 3677.jsonl --vocab GPT2/vocab.json --out result.json
    python3 -m unittest -v test_stock_audit.py
    sha256sum -c SHA256SUMS

Full raw is preserved separately by native runner owner. Partial closed prefix receipts remain (partial4.json validates 24/32 including complete bare/default/observe; partial_locked2.json validates 27/32 with incomplete locked arm). Partial data cannot qualify terminal. Synthetic tests validate strict chronology-only normalization (reject other sources/fields), ledger tampering, actual tensor shape and exact native vocabulary digest.
