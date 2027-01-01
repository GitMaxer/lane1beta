# P81 — явная ревокация старой версии источника и независимая новая версия без перезаписи history

**Native component contract, no default.** P74 (paired pending Bank append+packed role edit) допускает независимо enrolled distinct occurrence и сохраняет старый source живым; P81 проверяет другой жизненный цикл: старая версия явно отозвана внешним Registry, старый raw physical row и canonical role frame остаются только историческими bytes, новый заранее независимо объявленный source occurrence может быть enrolled и отдельно committed. Common/main/runtime untouched. No Flat/fact/decoder/teacher/W/physical tick. Существующие P58/P64 Registry/PilotScope/Bank и P63 RoleFrame используются без изменения. Не создаём реальную native logical source lineage или внешнее полномочие.

## Почему это не in-place revision

Native Registry хранит версию по ключу (scope, source_id). Он может стать current для новой revision в старом scope и сделать старую stale/revoked. Но P58 Session.register и P64 Registrar.begin **запрещают новую запись того же scope**, даже если старое событие отозвано. В двух actual fixture seed tests:
- Registry.revoke(old), Registry.add(new_same_scope, revision+1) действительно дают old не current/new current.
- P58 actual immediate register отказывает event scope already bound to another occurrence.
- P64 actual pending begin отказывает no pending merge or repeated event.
- Старый Bank digest unchanged. Итого 2/2 seed cases (4 actual component refusal calls).
- Проект P81 не переписывает и не сливает старую физическую строку, **same-scope active revision blocked**. P58/P64 не дают атомарной external Registry revision/cross-scope lineage API, поэтому нельзя обещать транзакцию реального факта или автоматически перенести его разрешение.

## Новый узкий контракт (только disposable fixture)

1. **ACTIVE_OLD**. Старый LiteralOccurrence independently enrolled, обычный actual P58 stock append committed. Заранее фиксируем immutable old physical row bytes (64D anchor, 2048D SDR, salience), old frame snapshot+pin, exact current scope/PilotScope lease, source ID/revision/raw SHA и exact BPE/RECIPIENT span. В отдельной fixture декларации указана ожидаемая новая независимая occurrence с **отличным scope**, тем же явно переданным logical source_id, strict revision+1 и точным новым BPE span. Эта external declaration не извлекается из похожести или Registry и не является real source/fact proof. Exact version grant conditional on this enrolled fixture.
2. **External actual revoke first** — только caller fixture вызывает Registry.revoke(old_occurrence); coordinator не вызывает Registry mutators. Seal требует ровно epoch+1, exact old _occ object explicitly in actual _revoked, old not current, expected new absent. Same old active ReadLease with exact issued RowReceipt must now resolve None revoked_or_changed_scope while Bank unchanged. Old RoleFrame detached from active pointer. Ongoing stale role/generation/source reads denied. Historical view raw old Bank row bytes + old role snapshot retained, pinned digest, execution_permitted=False; no API to restore them as a current source. Even a fresh old Packet with updated epoch fails native registry-current check. Old lease object then closed; original higher-level PilotScope remains only disposable owner lineage for future *new* source.
3. **External independent enqueue** — caller explicitly Registry.add(expected_new), with exact registered object identity, same declared logical source ID, new occurrence/scope/revision/bytes. Require exactly one additional epoch increment since revocation seal and new current, old revoked. bind_enrolled issues one exact current Packet; checks actual BPE receipt sites/ids equal predeclared changed role. Enrollment alone does not write Bank or expose active role. If add occurred before observed seal, extra epoch changes, wrong source object or copied receipt, refusal. This sequences externally observed mutations; native Registry itself cannot roll them back or prove source lineage.
4. **Private stage** — actual P64 staged native Bank APPEND + P63 role edit on private historical-frame restoration with pinned exact original encoder/kernel/format. Historical template restoration only mechanical; not current authority. Exactly one changed RECIPIENT role. Actual committed Bank and active frame pointer unchanged (no active version), pending Bank read refused. No score can authorize source/version or execute.
5. **Explicit fixture commit** — only exact grant, issued packet, current token, stage pin and epoch. P64 actual native commit consumes source usage once, RoleFrame pointer becomes new version together with Bank; old raw row/frame bytes remain exact. Prior scope/receipt/lease for old occurrence denied, current new read diagnostic execution=false. Generation monotonic 0→1(seal)→2(active new). Copied/replayed tokens or historic-active restore refused.
6. **Failure** — staged/post-Bank/post-role failures roll back **local computation only** to prior postrevocation, uncommitted Bank/frame (old history retained, no active version). Revoked old source stays revoked; enrolled new version is still enrolled unless external service revokes it; no hidden registry restoration/resurrection. A failed stage/commit consumes this one-shot grant and puts bridge in BLOCKED_NO_ACTIVE_VERSION; any retry needs new independent authorization and new fixture. Externally revoked pending version can discard private stage, no resurrection. No general cross-process/real-runtime atomic rollback claim; current native Registry external mutations are distinct irreversible steps.

## Exact component qualification

P74 archived replacement source inputs: 60 cases, seeds71/72, same 30 directed spans, CPU torch2.6.0+cpu, exact GPT2 native encoder, role_vsa and BPE receipt. P74 source+results hashes pinned in run.py; uses P74 exact BPE span constructor to derive physical input sites from fixed declared grammar. Independent immediate native Bank + dense full RoleFrame control receives same external revocation/enrollment order and exact declared source pair, separate Bank owner object. Actual candidate maintains original isolated PilotScope lease identity/owner. Neither control nor candidate obtains authority to execute an output.

| Check | Result |
|---|---:|
| Actual old Registry revocations (compare physical Bank unchanged) |60/60|
| Existing old issued native RowReceipt resolve after revocation, same still-open ReadLease |60/60 rejected|
| Exact old raw source row + canonical old frame bytes retained |60/60|
| Exact independently enrolled new versions separately appended with explicit commit |60/60|
| Same original disposable PilotScope lease identity |60/60|
| Native source Bank digest+new row/score and role reads exact immediate dense control |60/60|
| Initial active, new active and detached historical read tuples (4+4+4) |720/720|
| Native same-scope current revision append blocked |2/2 seed cases|
| Real output execution permission |0/60|

Old raw row and old frame bytes can still be inspected/decoded in a **private historical view**; never current source frame. New Bank row1 source projection matches actual native encoder slot anchor, row0 exact historical. New source role frame exact native dense recomputation. Native scoped reads return row/vector/score/resonance diagnostic only. This is mechanical lifecycle consistency, not truth/knowledge replacement, retention, or causal physiology. The archived source cases are input BPE receipts, not newly acquired memories.

50 explicit fault/refusal controls across two seeds (25 each):
- no actual external revocation, foreign owner, copied grant, early new enrollment before observed revocation;
- wrong independent occurrence, copied new LiteralOccurrence (fixture exact object), duplicate bind, copied new Packet, wrong literal role span;
- injected private Bank-stage failure retains no active version and no replay;
- duplicate stage, copied pending ticket, no explicit commit, discarded ticket;
- partial native Bank field assignment failure, after Bank commit failure, after frame commit failure — all local historical payload exact, new enrolled version still enrolled, old revoked, old active restoration refused;
- revoke expected new before staging or during pending; corrupted private usage or role state refuse;
- revoke newly installed current version and confirm current Bank/role reads denied, history not resurrected; unexpected external epoch blocks attachment;
- explicit same-scope declaration denied + actual P58/P64 same-scope revision blocked.

Every successful case additionally tests old current role reads denied both prior generation and current generation, repeated commit/bind refused, historical-active restore refused. Existing old native lease closes and cannot resolve again. None of these controls weakens or backdates Registry epoch/version.

## Decision and open boundary

Mechanical contract for historical old version + separately enrolled new version works in this exact disposable component. **Native same-source logical version/authority transaction remains blocked** until real source/fact registry can atomically authorize external version transitions and ensure historical non-execution across entire Flat. The current native Registry has no external authenticated logical-source lineage across scopes and no atomic rollback of external revocation+enrollment. The bridge's explicit fixture VersionGrant is not that authority. It is intentionally impossible to reactivate an old source by restoring historical frame bytes or a previously valid receipt after real revocation. No runtime promotion; actual authorized version lifecycle in full native owner, fact/cue/lease/read/write and learned old/new behavior still need qualification. Do not silently overwrite old physical rows.

## Reproduction

Use P74 pinned component sources and archived source receipt exactly. P74 parent directory experiments/knowledge_core_unification/purple_source_role_bridge_v74 and original three predecessors. Native code path and CPU torch/numpy/GPT2 assets same as P74.

    E=/path/to/lane1beta/experiments/knowledge_core_unification
    export PYTHONPATH="/path/to/lane1beta:$E/pole_writer:$E/pole_reader:$E/pole_witness:${PYTHONPATH:-}"
    export P58_DIR="$E/purple_hdvsa_occurrence_registration_v58"
    export P63_DIR="$E/purple_packed_role_lifecycle_v63"
    export P64_DIR="$E/purple_hdvsa_pending_usage_v64"
    export P74_DIR="$E/purple_source_role_bridge_v74"
    export P81_ARCHIVE=/path/to/lane1beta/reports/research/ca3_role_certificate_20261229/receipt.json.gz
    export P81_ASSETS=/path/to/data/gpt2
    # from P81 directory
    PYTHONDONTWRITEBYTECODE=1 python run.py "$P81_ARCHIVE" "$P81_ASSETS" --out replay.json
    cmp replay.json RESULTS.json
    PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_revision

No duplicated original archive, assets or runtime in deliverable. All source hashes checked by P74 and P81. Actual 60-case archive and 50 negative-control suite; complete repeat and frozen-result checks. No new physical ticks.
