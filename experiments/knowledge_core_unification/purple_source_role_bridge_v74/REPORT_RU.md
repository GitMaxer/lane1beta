# P74 — точный scoped Bank + packed RoleFrame: совместная транзакция отдельного события

**Инженерный opt-in component bridge, не Flat/runtime.** M00/M07/M18: композиция существующего P58 (ничего не доверяет похожести, требует enrolled literal occurrence), P64 (pending source-only native Bank append и одноразовый usage ledger), P63 (immutable packed role frame с native signed permutation и exact dense cleanup). Три исходных модуля и native код не изменены. Common Wave11 `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` native components pinned exact. No execution/fact/teacher authority, physical ticks or model training. No default. P74 tests actual CPU Bank and role arithmetic together, not a real organism state.

## Контракт: не превращать похожий вектор в разрешение на edit

В P58/P64 уже необходимы текущие Registry epoch, exact enrolled occurrence (source scope, source ID, revision, raw bytes, exact token sites/order, role and source class), та же **реальная PilotScope lease** с конкретным Bank owner, thread. P63 в одиночку проверяет immutable role payload/ticket SHA, но его convenience ticket — только fixture, не источник полномочий.

В P74:
- Для каждой строго заданной archived input pair проверены raw UTF-8 bytes / native GPT-2 BPE, конкретные пересекающиеся token-site intervals и literal RECIPIENT span с помощью реального `Tokenizer.prove`. Литеральная позиция выводится из фиксированной active/passive fixture grammar P63; не автономный parser и не string matching похожести. Старый и новый packet должны точно совпадать с respective RECIPIENT slot и полными source IDs role frame.
- Единственный разрешённый edit заранее объявлен в isolated fixture, только RECIPIENT, остальные 3 spans неизменны. Старый source event уже committed, новый source event **независимо enrolled, отдельный scope и occurrence**. Old/new bytes+version+span identity current, исходная frame snapshot pin, same native encoder и same Bank PilotScope identity/lease. Копии permit/token/packet, чужой scope, stale source version или совпадение сырого score не разрешают правку.
- `begin`: фактический P64 staged native Bank APPEND на private clone + P63 role edit на частной восстановленной frame. Проверяются точные staged bytes/row/delta и proposed frame SHA. Pending не меняет ни один committed component, old legal component reads остаются exact, новый pending source недоступен. `Stage.execution_permitted == False`.
- `commit`: только current exact pending token, explicit disposable fixture commit; валидирует и исходную native Bank stage, и prospective role pin. Actual source-only commit consumes usage delta once; затем frame pointer заменяется в том же isolated transaction. После любой ошибки восстанавливаются прежние Bank bytes, row ledger и canonical frame. Monotonic generation/consumed permit держатся **вне** восстановленного payload, не допускают повторный commit.
- `restore`: explicit exact restore token выдан только после успешного commit, исходный saved Bank clone/ledger + RoleFrame canonical snapshot rebuilt actual encoder; текущий postcommit pair pin, registry epoch, old/new occurrence current, та же original scope lease. При частичном restore восстанавливается postcommit snapshot. Restore возвращает прежний вычислительный **payload**, не откатывает Registry revocation/epoch и не реанимирует permit. Bridge generation увеличивается до2; старый frame epoch0 отдельно восстанавливается внутри component, но bridge read generation0 запрещён. Это disposable local rollback not production post-commit revocation protocol.

Важная граница: **append-only P58 не разрешает заменить существующую запись в том же scope**. Реальная in-place source revision и обновление факта не реализованы. Отдельно проверены same-scope distinct-source identity (оба current, отказ по APPEND-only contract) и actual source revision rollover (old receipt becomes stale, отказ). Мы не выдаём новую semantic event identity из вектора и не скрываем отсутствие true native fact version authority. Same-role span binding допускает новый независимо enrolled source event, не изменение старого объекта банка.

## Native setup и paired dense control

Тот же exact archived source receipt [ca3_role_certificate_20261229/receipt.json.gz](https://github.com/GitMaxer/lane1beta/blob/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/reports/research/ca3_role_certificate_20261229/receipt.json.gz), SHA256 `218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a`. 60 replacement cases, seeds71/72, same supplied fixed grammar P63. CPU torch2.6.0+cpu, exact native BPE encoder and role_vsa source hashes verified. Exact P58 registration.py, P64 pending.py and P63 lifecycle.py/run.py source hashes verified in `run.py`. Separately initialized Bank owner arms share same event declarations and encoder seed, not same owner object; inside each paired candidate original PilotScope lineage remains exact.

Control: ordinary P58 immediate native source-only registration plus independent P63 full dense role recomputation, same old/new declared receipts. Candidate: pending source registration + packed role edit. Compare exact native Bank digest/row/usage and actual scoped read results as **diagnostic**, never permission to output; role read includes actual raw signed bytes, four native competitor scores, winner, cleaned native trace and 516D projected column. Independent native source physical anchor: actual 2048 binary slot from exact observed token sites -> normalize(actual encoder.w_proj @ slot). Confirm new row is exact 64D anchor; old physical row digest unchanged.

## Results

| Check | Result |
|---|---:|
| Exact old/new recipient sites and literal BPE witness |60/60 cases|
| Pending old committed Bank/role/read exact and new source lookup refused |60/60|
| Commit actual Bank digest and old/new scoped read vs immediate dense stock |60/60|
| New actual source anchor and old physical row exact |60/60|
| Original Bank/PilotScope lease unchanged through edit/restore |60/60|
| Exact same paired payload after restore |60/60|
| Role tuples exact (4 roles ×4 stages ×60): initial/pending/commit/restored |960/960|
| Untouched cleaned role trace+516D column exact |180/180|
| Untouched raw role vector changed despite cleaned parity |180/180|
| After commit old full-source score changed |0/60|
| Execution permitted from diagnostics |0/60|

Packed edit affects 78–152 lattice destination coordinates (median105.5). Actual native usage mass .75 in36 cases and1.5 in24, total63; each private stage consumed once. **No overlap** between new usage support and old bank row support in all60, nor substantive old full-source query support (>1e−6, native epsilon background as P64). Thus no old full-source score change in these specifically disjoint cases; this is consistent with P64's overlapping support drift, not a general old score freeze or semantic preservation guarantee. Unchanged cleaned traces do not mean unchanged native spikes, free answers or old learning.

56 explicit negative/failure checks (28 each seed) including:
- Copied permit/pending/source packet, foreign Bank, foreign actual PilotScope lineage, foreign bridge pending token, overlapping two-role edit, wrong reciprocal literal span, duplicate pending, missing explicit commit/restore, cancelled commit.
- Tampered pending usage and role frame, injected after private Bank stage.
- Actual P64 bank field failure / failure after complete Bank commit / after role commit — **cross-component exact rollback**, bank new row not accessible, frame restored exact.
- Incomplete paired restore after bank restoration (postcommit pair exact rollback), copied restore ticket, then exact explicit restore.
- Revoke current old/new source or change external epoch while pending: commit refused, no undo of registry evolution. Revoke either source after commit: restore refused, current payload not mutated.
- Independently enrolled current same scope different source identity refused; new revision in same scope/source invalidates old receipt and paired edit refused. Closed scope denied.

Additionally every successful case tests stale generation read, duplicate commit, duplicate restore, prior permit reuse and new-row read after restore: rejected. Tests compare payload before/after, not exceptions alone; where Registry changes, compare physical payload excluding external epoch and verify external epoch not rolled back. No arbitrary thread/process/shared owner crash recovery: this is single-threaded disposable Bank+RoleFrame with controlled failure points. Registry authority is pre-enrolled fixture; in-place lifecycle requires future external real source/fact provenance.

## Reproduction

Use pinned common native modules, official GPT2 BPE assets, same archive as P63. The delivered modules import sibling P58/P63/P64 or exact override directories. Native component paths need to be on PYTHONPATH:
```bash
E=/path/to/lane1beta/experiments/knowledge_core_unification
export PYTHONPATH="/path/to/lane1beta:$E/pole_writer:$E/pole_reader:$E/pole_witness:${PYTHONPATH:-}"
export P58_DIR="$E/purple_hdvsa_occurrence_registration_v58"
export P63_DIR="$E/purple_packed_role_lifecycle_v63"
export P64_DIR="$E/purple_hdvsa_pending_usage_v64"
export P74_ARCHIVE=/path/to/lane1beta/reports/research/ca3_role_certificate_20261229/receipt.json.gz
export P74_ASSETS=/path/to/data/gpt2
# from P74 directory:
PYTHONDONTWRITEBYTECODE=1 python run.py "$P74_ARCHIVE" "$P74_ASSETS" --out replay.json
cmp replay.json RESULTS.json
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_bridge
```
Actual 60-case runner + 56 fault checks, frozen results and complete independent wrapper replay. No copies of original source/archive/runtime in P74. Component integration only; no fact/source/native execution claims, no new physical ticks.
