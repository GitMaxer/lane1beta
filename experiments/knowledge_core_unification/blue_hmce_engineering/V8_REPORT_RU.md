# V8 — адаптивный жизненный цикл разрежённых property bridges (source-only)

## Реализация
`lifecycle_v8.py` — отдельный opt-in sidecar, не новое широкое HMCE ядро и не патч живого Flat. Расширенная finite source grammar принимает exact literal ref R000–R999, имена (намеренно повторяются у различных ref), A mass и B kind/texture, literal situation; оба участника, роль/вопрос — реальный source receipt, **не** признаки estimатора A/B. Никаких teacher token IDs, выбранной роли или native output/read в property bridge. 

- **Стабильный anchor:** literal ref → V1-style deterministic 20D anchor, bytes сохраняются пожизненно. Новое raw observation, имя, новый category/context не перезаписывают anchor. FIT/CAL refs приписаны split; новая совместная запись известных ref допускается в ledger как observation, но не как новый independent-family vote.
- **Append-only slots:** (axis, literal category) получает следующий постоянный индекс только после двух независимых FIT/CAL окон с ≥2 families на split. Нельзя переиндексировать или переиспользовать зарезервированный index при revoke. Pending votes перепроверяются по live source evidence. Не подтверждённая или out-of-cap категория остаётся raw evidence, не writable chart slot.
- **Sparse per-axis chart:** ключ (literal context, B axis, A→B/B→A, exact category label subset). Каждая chart matrix pin immutable slot IDs, новая схема категории может сосуществовать в том же context без перезаписи прежней. При пересечении схем предпочтение меньшей старой схеме для уже известных labels; новые labels обслуживаются только подтверждённой новой схемой. A scalar mass fixed normalization, B axis one-hot. A→kind coefficients4 (1×2+2), kind→A3 (2×1+1); texture-независимый канал не получает ненужных карт. 
- **Квалификация:** два строгих независимых source-family windows (новые literal refs, disjoint FIT/CAL), затем pooled FIT-only affine ridge и CAL (absolute error≤.8, gain≥.08 и positive FIT improvement относительно shared-all, matched-row shared, same-shape shuffled map, fixed FIT mean, equal-context blind bank). Blind bank stores one map per observed comparator context, same total coefficients as hypothetical local bank and evaluates one affine map selected by context-independent ref hash. Dense all-axis comparison is diagnostic (больше coeff, не admission authority). При отсутствии cross-context comparable support локальная карта не получает claim. 
- **Жизненный цикл:** unrelated charts exact; новая qualified revision существующего chart key требует новые независимые окна, pooled qualification и ≥.08 gain над действующей картой на fresh CAL. Старые bytes неизменны в архиве. Два независимых failed windows retire; если replacement не помещается при подтверждённом старении, старая authority retired, а не silent overwrite. `correct(source_id, expected_revision,new_raw)` и `revoke(source_id,expected_revision)` немедленно quarantine ровно maps, фактически использовавшие этот source/revision, включая comparator FIT evidence. `restore(source_id,expected_revision)` возвращает исходные raw bytes с revision+1, **не** старую authority и не дополнительный independent vote. Ledger хранит history; источник/identity/split leak refused. 
- **Budget:** active coeff cap и total active+archived coeff cap, persistent serialized logical payload cap (включает literal raw history, anchor bytes, map coefficients/support, slot indices, reports). Transactional append/correction/revoke/restore; при memory cap возврат к предыдущему состоянию. No eviction or implicit re-index. Temporary fit coeff peak отдельно, не равен RSS/всей памяти Python. 
- **Native-facing API:** `sidecar(raw,base_query:float32[64])` всегда возвращает точно те же native query bytes и immutable payload с обоими фактическими участниками/anchor SHA/observed fields/exact spans, map SHA+slot IDs и bounded residual≤.25 observed target norm. Prediction не подменяет факт и не impute missing. Unknown ref source/unknown context/schema/out-of-fit mass/disabled/unqualified maps → no predictions. Query/role changes не выбирают, чьи свойства выдавать. `snapshot/verify_snapshot` exact serialized map arrays, source versions, slot/anchor mappings, authority/report hashes, execution_permitted=false. Никакого native write / event claim. 

Это актуально к выявленному R8 upstream erasure: когда primary_filter полностью стирает фактический mass span, дальнейшая физическая read geometry не может отличить этот вход. V8 явно сохраняет source-witness свойства в sidecar перед любым будущим fusion; она не утверждает, что sidecar сама восстанавливает physical event или разрешает native write.

## Последовательное накопление source maps и точная сохранность
Fresh detached worlds seed3943 A→B затем B→A, seed3947 B→A затем A→B, разные literal ref cohorts (offset0 /300) и measured mass ranges. 16 независимых окон ×128 exact source rows =2048/world, всего4096 raw source strings. Порядок относится к допуску **направлений property bridge**, не к обучению Flat EOS/ответам. Повторные source query/role variants dedup per ref/context/actual property tuple, не независимые голоса. 
|этап|action|active coeff|allocated active+archived coeff|slots|
|---|---|---:|---:|---:|
|0–1|first direction, Dawn/Night opposite law|8 (3943) /6 (3947)|8/6|4|
|2–3|second direction, fresh disjoint refs|14|14|4|
|4–5|new literal Dusk context, independent Anchor comparator|21|21|4|
|6–7|new categories cloth/stone, Mist/Storm opposite law|35|35|6|
|8–9|otherwise qualified Fog, active coeff cap full|35|35|6|
|10–11|Dawn law reverses, independent comparator, v2 revision|35|42|6|
|12–13|fresh random law Null, no admission|35|42|6|
|14–15|glass/paper vocabulary cap full, maps refuse|35|42|6|

2/2 worlds: old chart digests exact **204/204** unrelated checks total (102/world), prior anchor bytes exact1920/1920 (960/world), old slot indexes exact144/144 (72/world). Previous held Dawn/Night source evaluations exactly unchanged after unrelated Dusk/Mist/Storm expansion. First drift window no revision; second independently qualified revision replaces only two Dawn kind direction charts each world, archive retains exact v1. Old-law Dawn held prediction intentionally degrades when same literal situation's law has changed (3943 A→B .26531→2.55102, B→A .20118→3.27811; 3947 .125→3.125 and .10133→3.56287). **Не** claim simultaneous retention of contradictory old law. If old/new mechanism coexist, need further context/revision-qualified world distinction; archive permits audit and explicit requalification, not auto-return to stale authority. 

At each world 2 qualified Fog direction attempts separately refused by active cap; 2 new category slots and 4 potential charts Foil/Veil refused by slot cap. Same-context new category schemas coexist with old byte-exact maps (unit check). Unit check full total coefficient cap: newly qualified replacement blocked, two failed old windows cause old chart retired, not keep unsafe stale map. 
Revocation of actual supporting source quarantined exactly one Night direction per world (first-direction source support windows distinct); restore revision+1 retained maps retired, active coeff31/32 not35. Correction of shared FIT source invalidated exactly four Mist/Storm charts that *used* this comparator receipt; unaffected maps all exact. Final active coeff17 /18, allocated42 (active+archive7 maps), no anchor/slot overwrite. 
Budget configured max active35 coeff (280 bytes), max all active+archive56 coeff (448 bytes), slot max6, persistent logical snapshot max8 MiB. Peak actual active35/all42 (336 bytes) plus peak temporary model coeff32 (256 bytes) during fit calculation; no claim total process RAM (source input matrices, Python overhead excluded). Final serialized payload 1,577,502 /1,576,768 bytes, 128 stable anchors/world=10240 bytes, raw history267264/267780 bytes. Exact snapshot verification2/2. 

## New measured relation/property holdout and controls
At initial Dawn/Night, new Dusk, new Mist/Storm and revised Dawn law checkpoints: new ordered known-ref pairs formed from distinct source groups, independently crossed orientation/query, new joint fact relations at same literal situation (asserted no exact relation_key in live ledger), plus new in-range actual mass interpolation. No held fit. Known individual property association measured on new dyads; no hidden label, no learned relational token inference. 6 checkpoint-context panels/world ×2 =12, each 64 new ordered relation raw sources+32 interpolation raw sources; 1152 source sidecar receipts all exact stock query. 384 unique measured new-pair rows/direction across12 panels;192 interpolation rows/direction. Aggregate observed normalized error:
|held|direction|sparse local|dense all-axis|shared|matched-row shared|equal-context blind bank|same-cap shuffled|fixed mean|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|new pair/fact|A→kind|.178815|.178815|1|1.012979|1.011818|.922719|1|
|new pair/fact|kind→A|.139510|.139510|1|1.011395|1.010824|.901380|1|
|mass interpolation|A→kind|.109858|.109858|1|1.012937|1.011744|.921368|1|
|mass interpolation|kind→A|.001275|.001275|.861765|.873160|.872589|.763145|.861765|

Sparse A→kind 4 coeff vs dense A→B full8; sparse kind→A3 vs dense full5. Same relevant-axis error with fewer actual coeff in this designed property law. Not V7 direct numeric comparison: V7 A→B metric also includes independent texture, V8 reports target axis only. Dense control not admitted/allocated persistently. Matched-row shared same fit count, all-shared sees more data; blind context-bank same per-prediction affine cost and hypothetical total contexts allocation; no actual energy/tick claim. 
Fresh random negative control seeds3907/3911/3923, disjoint literal ref offsets500/600/700, random balanced binary kind labels assigned independently across groups/context/windows, comparator Anchor direct; 24 route-window tests 0 qualified. Global same-law fresh3931 offset800, 16 route-window tests0 qualified (no unnecessary local chart). Main lifecycle Null random also no local. Total control raw sources separately deterministic generated 1024, not native. V8 focuses contextual sparse lifecycle; global shared-only successful estimator in V7, not silently granted new local authority. 

## API and reproduction
```python
m = LifecycleV8(Config(enabled=True,max_slots=6,max_active_coefficients=35,max_total_coefficients=56))
m.append_window(actual_exact_v8_sources, window=0, directions=('A_to_B',))
# later truly independent source-family evidence
m.append_window(next_exact_v8_sources, window=1, directions=('A_to_B',))
r = m.sidecar(actual_raw_bytes, native_q_float32_64)
# r.vector == original native query, r.payload measured facts and optional residuals
```
13/13 CPU unit tests pass 5.829s; source-group/role/query integrity, immutable slots and charts, two-window gate, both direction orders, context/slot expansion, same-context coexistence, budget refusal, revision, archive, revoke/restore, memory transactional rollback, unknown source, random/global no-local, snapshot tamper checks. No native read/write/learned response. Full exact source raw history, matrices/support SHA, per-case held sidecars and diagnostics in v8_receipts.json.gz; stage metrics and controls in v8_result.json. 
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_lifecycle_v8.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v8.py --out v8_result.json --full v8_receipts.json.gz
sha256sum -c V8_SHA256SUMS
```
V1–V7 frozen, Blue only; no native owner process, no main/HMCE peer branch modifications.
