# V9 — source-qualified bounded typed salience на фактических retained BPE occurrences

## Узкое место и граница кандидата
R8 actual G2/3461: числовые/ref BPE были отброшены primary_filter, затем идентичный clause vector/CA3 q; G8 отдельно занимается сохранением исходных BPE sites. Даже если exact short BPE retained, stock compute_stimulus_vec64 даёт короткому значению .25, длинному содержательному слову ~3.5; малый исходный contrast может остаться. V9 не новый токенизатор, не исправление G8, не native owner/decoder patch: исследует **веса фактических сохранённых token occurrences** перед temporal transmit. Actual native acquisition/availability/EOS не проверены.

`TokenInput.from_arrays` принимает raw bytes, exact full token IDs/decoded pieces, ordered retained occurrence **indices** (не поиск токена по ID), actual vector float32[n,64] и actual positive base weights float64[n], exact actual native **pre-temporal normalized analog** float32[64], source/revision, provider+owner SHA и evidence class native_adapter/synthetic_fixture. Decoded pieces обязаны реконструировать b' '+raw, один ID должен иметь одинаковые decoded bytes и token vector в рамках и между calibration receipts того же provider; supplied native analog проверяется повторением sequential float32 weighted sum и normalization (≤2e-6). Caller обязан независимо подтвердить, что native adapter действительно снял эти данные из нужного owner; evidence label SHA не физическая аттестация. Не смешивать synthetic/native или разные provider. Candidate не вызывает tokenizer/get_vec/native owner.
Литеральный parser V4/V7/V8 known single-event grammar даёт **обоих** участников; ref/mass/typed B span или field markers должны быть полностью представлены retained BPE pieces, вне exact literal span только whitespace. Partial, mixed, missing, ambiguous span → exact stock bytes. Никакого target answer, selection по запрошенной роли, hidden teacher token, нового identity code, injection или нового BPE ID. Stable literal ref provenance остаётся в receipt; существующие anchors не меняются. Query/role/context/action/name (вне donor policy) unchanged weights. Actual model/source seam must run before temporal transmit; q после temporal transform неприемлем как base analog.

## Три узких политики (fixed и adaptive)
`salience_v9.py` / `salience_marker_v9.py`:
1. Category donor: до .20 actual B kind/texture weight передаётся ref/mass occurrences **внутри** каждого участника; max ×3 recipient weight.
2. Field-local marker donor: фактически retained буквальный field-marker `ref` и/или общий BPE `R` prefix→ref digits; `mass` marker→mass value, бюджеты **каждого локального поля** точно сохранены. B categories, name, query/action/role/context weights untouched. Если exact marker/prefix отсутствует или merged невозможно безопасно разделить, abstain.
3. Pooled marker donor: общий pool exact retained type markers в пределах одного участника (может передать часть mass-marker budget ref suffix), сохраняет per-participant budget, B and unrelated weights unchanged.

Fixed (.10 transfer fraction,.50 share) explicit control, не learned gain. Adaptive predeclared grid fractions(.05,.10,.15,.20) × ref-share(.25,.50,.75): FIT-only source contrast selection, independent CAL required; no tuning on held. Exact one-factor source pairs by literal identity_set, orientation, quantitative, categorical, query, context, template, alias; ≥2 disjoint pairs и ≥2 independent ref-pair families per factor per FIT/CAL; ref equality split lifetime, actual source bytes unique, source schema fixed. For targets identity_set/quantitative gain ≥.0005 cosine distance, ≥10% stock, ≥.0002 both weight- and angle-matched shams. Protected axes ≤10% erosion (small absolute noise guard); orientation/category/query must have measurable contrast. No fit if one required pair cannot produce qualified mechanical candidate+sham. Не ослаблять threshold или выбирать только удобный ref/mass axis после неудачи.

Per-source positive weights, total weight unchanged (per-participant both policies, additionally each field field-local policy), unrelated token weights exact, donor≤20%, actual radial scale change bounded .12, actual normalized analog angle≤.20rad; shrink transfer if necessary, degeneracy refuse. **Weight-dose sham**: deterministic bounded permutation/alternative allocation within exact eligible groups, same per-participant transfer L1, positivity/caps, unrelated weights unchanged, same normalized analog norm. Selection only nearest physical angle/radial dose, not semantic outcome. If no valid distinct sham, refuse both. Exact equal *angle* is separate **post-aggregate geometric sham** along weight-sham tangent, not claimed achievable by positive token weights. Report pre-normalization radial changes separately; native normalization changes relative aggregate contribution even when unrelated weights exact, therefore protected source contrast gate.

## Fresh detached receipts
6 worlds with new literal ref groups (offset12–72), new names, measured mass 4/8/12 and categories glass/paper/stone, matte/glossy, actual public native GPT2 vocab+merges SHA verified, **synthetic per-token vectors** (same token ID always same vector, explicit synthetic provider/owner). 3 informative seeds3991/4001/4003, weak ref4013, weak mass4019, aliased-short4021. 72 exact source strings/world (pilot FIT24 CAL24 held24, ref groups disjoint), total432 distinct raw sources. Exact BPE tokenization fixture uses native stopword/ACh arithmetic and full retention, not actual G8 filter behavior. 3 policies×6 worlds =18 models, 216 FIT grid trials (5184 source candidate/sham computations); **0 FIT-selected, 0 CAL-qualified**. Conservative adaptive stock always. 3888 per-source detached proposal receipts (fixed/adaptive/best FIT-objective diagnostic); adaptive1296/1296 exact stock, fixed1271 bounded and25 no feasible matched weight sham exact stock; detached best objective same counts. Best FIT objective is explicitly **failed detached diagnostic**, not selected or deployed.
Physical-dose mechanical maxima across nonzero proposals:
- total positive weight difference1.421e-14;
- candidate vs weight sham transfer L1 difference8.882e-16;
- normalized analog unit norm error1.192e-7;
- pre-normalization weighted-sum radial change≤.05969;
- exact angle sham discrepancy1.190e-8 rad;
- actual **weight-sham** angle difference≤.013068rad (not falsely equal angle). 
No real physical reads, no event availability claim.

Mean informative 3-world held cosine distances, best **unqualified FIT-objective** candidate vs stock and shams:
|policy/factor|stock|candidate|equal weight-dose sham|exact angle sham|
|---|---:|---:|---:|---:|
|category donor ref|.0004011|.0030044|.0033903|.0033099|
|category donor mass|.0001419|.0013012|.0009858|.0009699|
|category donor B|.0400555|.0272605|.0271538|.0273517|
|field-local marker ref|.0004011|.0008219|.0005160|.0005255|
|field-local marker mass|.0001419|.0013422|.0013562|.0013737|
|field-local marker B|.0400555|.0420747|.0420898|.0421050|
|pooled marker ref|.0004011|.0024258|.0030868|.0030927|
|pooled marker mass|.0001419|.0013678|.0010637|.0010707|
|pooled marker B|.0400555|.0428226|.0427452|.0427489|

Вывод: простое усиление коротких значений может увеличить source contrast, но оно **не** гарантирует содержательного превосходства над равно-дозовым перераспределением. Category donor разрушает categorical signal (≈32% erosion при best objective), хотя ref/mass растут. Marker donor реально сохраняет категориальные веса, и B contrast не падает; field-local улучшает ref относительно sham, но mass не выигрывает, pooled улучшает mass относительно sham, но ref не выигрывает. Целенаправленное перераспределение budget между двумя короткими факторами даёт компромисс. Weak/aliased short control: если actual token vector contrast отсутствует, увеличение веса его не создаёт; target gains≈0 → отказ. Fixed .10/.5 controls отдельно сохранены. Не ослаблять joint gate, и не переносить синтетический coefficient в actual native adapter.

## Actual native seam API
```python
w = TokenInput.from_arrays(source_id, revision, actual_raw_bytes, 'runtime',
    'native_adapter', actual_provider_sha, actual_owner_sha,
    full_ids, actual_decoded_pieces, retained_occurrence_indices,
    actual_retained_float32_vectors, actual_positive_weights,
    actual_pre_temporal_normalized_analog)
m = PooledMarkerSalienceV9(Config(enabled=True,seed=seed))
p = m.propose(w,mode='fixed') # explicit fixed control only; adaptive requires independent actual FIT/CAL
# when p.status == 'bounded_source_salience':
# native runner may apply p.weights using exact stock weighted sum and verify p.analog;
# matched weight-control p.weight_sham/p.weight_sham_analog;
# p.angle_sham_analog separate post-aggregate control, not actual weight realization.
# on abstain p.weights and p.analog are exact supplied original.
```
For calibrated adaptive: instantiate fresh in-process candidate, provide independently verified actual FIT/CAL TokenInput from same vector provider with independent ref groups, `observe(w)`, `fit()`, only if report.qualified; exact snapshot verify detached not imported authority. Actual runtime provider/evidence mismatch or token ID→vector/piece drift refuses. Fixed variant deliberately accessible as mechanical baseline, no claim learned. No native owner, mutation, W/CA3 write, or teacher control in this module. R8 actual token-erasure diagnosis still requires G8 physical preservation; V9 cannot reintroduce omitted occurrences. Next productive direction: native actual source evidence, compare stock vs fixed marker reweight vs exactly matched q tangent sham, preserve event availability and unrelated B/role contrasts; if source-only gate fails, remain stock. 

## Reproduce / artifacts
10/10 unit checks, 1.139s CPU: repeated BPE ID consistency, exact bytes and pre-temporal baseline, partial ref/marker refusal, category donor budget, field-local budget and B untouched, pooled group budget, degenerate vector refusal, independent ref/provider, aliased null calibration refusal/snapshot verify. Full exact source/token/vector/weight fixture bytes, all grid qualification metrics and per-proposal receipt/dose SHA included in v9_receipts.json.gz, summary/held diagnostics v9_result.json. Asset SHA pinned official public GPT2 cached native assets.
```sh
# Python with native regex dependency, cached public native GPT2 assets:
LANE1_GPT2_ASSETS=<gpt2-vocab-and-merges-dir> OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_salience_v9.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v9.py --repo ../../.. --assets <gpt2-vocab-and-merges-dir> --out v9_result.json --full v9_receipts.json.gz
sha256sum -c V9_SHA256SUMS
```
Blue only, V1–V8 frozen; no changes to shared/main or peer HMCE branch. 
