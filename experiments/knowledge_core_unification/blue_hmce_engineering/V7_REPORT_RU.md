# V7 — настоящие новые отношения известных сущностей и квалифицированные A/B property-only bridges

## Исправление исследовательского дизайна
V6 установил, что в held «новой» категории V4 все 96 core distances были нулевыми: менялся literal situation, но не направленная пара/факты. Это не тест нового сочетания знания. V7 `crossed_v7.py` сохраняет два наблюдаемых участника, явные ref anchors, A mass, B kind+texture и роль/контекст/форму вопроса, но задаёт по четыре непересекающиеся ref-pair семьи FIT и CAL (8 известных ref в каждом cohort), два независимых окна по две семьи на split. Новые held-known отношения сознательно повторно используют **известные ref**, но не прежнюю ordered pair/fact relation; это проверка composition, не независимый unseen-identity holdout V3. Unknown ref отдельны. Source-family ключ = (literal situation + directed core relation, template), не вопрос; FIT/CAL/held source families disjoint. Paraphrase содержит прежний semantic relation key специально, но новый template/source family. Для настоящих novel categories relation/core key отсутствует FIT/CAL; каждого известного участника и его наблюдаемые компоненты уже видели **в том же literal situation**, кроме category новых непосредственно наблюдаемых атрибутов. Role orientation × literal query role независимо crossed 2×2 внутри каждого точного episode, включая new attribute-bearing vs control participant. 

Полная панель 912 source rows на task identity/mass/kind/texture/badge, всего 4560 raw source strings, FIT256 CAL256 held400 per task; 128 FIT+128 CAL+200 held независимых source-family keys/task. Compact pilot336/task (2+2 семей, один property window, не qualifies two-window bridge). Held:
- known relation opposite-template paraphrase64;
- **genuine** new ordered known-ref pair64 (не было даже unordered pair);
- new fact composition64 (из ранее наблюдаемых локальных tuples, но совместная направленная fact relation новая);
- new directly observed mass/kind/texture64 each (новое A=11, kind=stone или texture=matte; вопрос независимо может касаться нового или control ref);
- unknown ref geometry/refusal16, no learned target.

3 seeds 3713/3719/3727 × 5 task panels: source V6-style directed core geometry excludes query/context/template, dimensions58 (64D direction with query/context below). На каждом task 192/192 known para seed-cases exact core distance0; **0 exact collisions** на novel held categories: min L2 across3 seeds new pair1.16470, new fact.58074, new mass.26287, new kind.45728, new texture.46863, unknown ref1.58725. Это настоящие новые source geometries, не evidence acquired language ability. Exact source bytes, split, source-family SHA, core SHA, teacher provenance в v7_panel_result.json.

## Target provenance и прежний G2
`teacher(raw)` отдельная функция: identity/display name, queried mass/kind/texture извлекаются из конкретного literal span, byte-check exact; правило выбора посылает грамматика, не candidate и не evidence самостоятельного освоения роли. Это visible-value interpretation/copy diagnostic нового сочетания. 896 targets/task exact observed span +16 unknown no target; arbitrary badge task 896 **no target** по умолчанию +16 unknown only. Независимое приобретение hidden arbitrary badge требует отдельного component qualification, а не угадывания. 
Проверены pinned V4 crossed_panel.py SHA 32a924a4b89b642a9afd9df1fbfb883c1d22d0143467d945a7a82e1946423e9f и G2 run_v4_gate.py SHA c869c6b49f7f927680601bd8c64643f2d10bcc4ca7d00e7d2973702bdb314fed: G2 lines16/28/31 native train обе FIT/CAL (96), hidden per-ref badge teacher из V4 и exact absent-in-input проверка, unknown ref no target. G2 prereg прямо отмечает strict seen gate not precondition. Следовательно, G2 измеряет перенос **произвольной связи ref→badge**, если такая связь была приобретена; при отсутствии independently demonstrated ref acquisition нельзя приписать неудачу именно ролевой композиции. Старая novel категория была только новым situation. Не переписываем результаты G2 и не делаем новый efficacy-анализ G2.

## G5b компактная нативно-совместимая панель
`compact_v7.py`: 48 native training rows (FIT24/CAL24, по 2 непересекающиеся ref-pair семьи, metal12+wood12 в каждом split), 32 held:
|раздел|число|teacher|
|---|---:|---|
|opposite-template known relation|8|metal4 wood4|
|genuine new ordered known-ref pair|8|metal4 wood4|
|genuine new fact composition|8|metal4 wood4|
|new visible kind stone|4|stone2 wood2|
|unknown refs|4|нет|
Все **Dawn**, role×query 2×2 в каждом episode. 48 train semantic+query keys, gate_key = (exact literal context + directed refs and source facts, literal query marker, facet). Только 8/8 known para keys совпадают с train; 0 new keys, unknown unscored. Exact GPT2 tokenizer-only audit (никакого Flat owner): vocab/merges official asset SHA совпадают native runner; prompt ids всех80 декодируются в b' '+raw, metal6147 wood4898 stone7815 single BPE; 76 known expected token+EOS sequences и 4 no target. Teacher ids исключительно в audit/runner, не direction. 

`DirectionV7(enabled=True,seed=...).enroll(train)` требует FIT/CAL ref/source-family disjoint, независимый source-gate на swap/query. 3/3 seeds qualified: по 12 swap+12 query contrasts на FIT и CAL, 2 семьи на каждом; 76 known direction, 4 unknown refusal на seed. `direction(raw,mode='canonical'|'global_sham')` immutable unit float32[64], raw 64D geometry, stable anchor SHA, separate optional property residual bytes. V6 symmetric identity + antisymmetric role contrast/directed path, actual source A/B facts, query/context literal separate; нет выбора target participant, нет native q/output read/teacher in candidate. Matched signed-perm sham exact same direction norm, actual owner tangent angle/norm and dose outside at existing seam. Unknown direction None→stock. Никакого native owner run V7. 
`attach_property(bridge)` требует exact source ledger enrollment, rebuild from actual source observations and verify exact snapshot; reject foreign-law map. Residual только в A/B common+role block slices, post-sketch norm bounded ≤.25 of actual fact geometry; возвращается **отдельно**, автоматически не смешивается с direction. Compact has only one context/window and no qualified property bridge, residual None; не подставлять положительную контрольную law map в G5b. 

Hidden badge plan separate: 8 known refs×2 direct ref-only train +2 independent held_direct paraphrases (32 prompts), arbitrary color absent prompt, exact one BPE teacher label verified. Before relation badge transfer **both** independent direct held free exact badge+learned EOS per ref must pass at qualified actual native owner/seed. Caller supplies qualified badge response + independent acquisition receipt, not candidate. Failed refs diagnostic only; unknown ref no target. SHA syntax alone not proof of actual component learning. Full compact records, exact token ids, direct badge plan, gate and direction receipts in v7_compact_result.json. 

## Property-only canonical A/B bridges
`property_bridge_v7.py`: отдельный опциональный source property estimator. A scalar mass/10−1, B two-axis multihot (kind/texture, vocabulary fixed after first FIT window). Только actual measured values from both participants; no identity/role/path/query or output target feature in regression. Literal context selects chart. Ref used only for independent grouping / source support / capacity sham. FIT-only weighted affine ridge (equal ref-pair group weight), independent CAL, zero learned context feature in common map. Per map 8 coefficients A→B (1×4+bias4), 5 B→A (4×1+bias1), same actual dimensions/coefficients across local/shared/route-sham, exact same one affine operator cost per prediction. 2-context local total26 coeff=208 FP64 bytes, shared common13=104; explicitly add equal-total **blind 2-map bank** (26 coeff, choose one map by ref hash independent of context, both maps balanced context source subsets), so matched total allocation and one affine map application, not energy measurement. Separate observation-count matched shared, wrong-route control. 
Qualification: local each direction/route needs two source windows with disjoint ref-pair families, every window FIT≥2/CAL≥2, pooled same strict CAL gain≥.08 vs shared-all, matched-row shared, opposite route, equal-total blind-bank; local absolute CAL≤.8 and positive FIT gains. Shared itself qualifies against static FIT mean baseline. No held fit. Deduplicate all equivalent per-ref/context measured tuples across query/role/template: 512 raw source rows per law world, 1024 participant observations ->256 unique, 128/window, 32 unique per context/split/window. Nothing counts duplicated query as independent measurement. Explicit fixed two-window component, not yet online retirement/revision engine. 
`sidecar(raw, native_q)`: output **byte exact native float32[64] input** in all modes including active. Returns immutable participant measured properties/span receipt, optional qualified prediction + bounded residual (≤.25 observed target norm), never overwrites observed values or imputes missing. Unknown ref source and unknown/out-of-FIT-support category/range refuse. Disabled default, control flags explicit, snapshot exact coefficient bytes and provenance audit only. 

## Controlled property results (not native)
3 distinct law variants (different measured numeric ranges, categorical labels and templates) ×3 laws, 9 worlds; each 2 independent windows over different ref families and disjoint FIT/CAL cohorts. Positive law context flips A↔kind relationship, texture independent; global law same relationship across contexts; linear-null XOR parity has exactly zero affine association (not full statistical independence). All fixed predeclared, no target IDs, no threshold relaxation. Native actual data not tested. 
- contextual: **12/12** local directions (3 variants×2 contexts×2 directions) qualify both windows+pooled, common shared0/6;
- global: **6/6 shared** directions qualify, local0/12 (no unnecessary contextual map);
- linear-null: **0** shared/local directions qualify;
- full actual V7 crossed independent property panel also0 (unit tested). 

Held new known-ref pair/fact source relations, no held fit, per route 128 unique measured tuples; in-range previously unobserved estimated mass interpolation (64 unique/route) separately. Mean normalized property error across3 variants×2 contexts:
|contextual law held| direction | local | shared-all | matched-row shared | equal-total blind bank | wrong route |
|---|---|---:|---:|---:|---:|---:|
|new dyad/fact| A→B |.57659|1.00000|1.00834|1.00618|2.01895|
|new dyad/fact| B→A |.12091|1.00000|1.01339|1.02059|3.50703|
|new A interpolation| A→B |.54518|1.00000|1.00809|1.00605|1.98754|
|new A interpolation| B→A |.00130|.88039|.89379|.90098|3.38743|

Global law local = shared on held, null new dyad/fact all≈1; no false local admission. A→B error floor from independent texture, B→A affine mass ambiguity within low/high kind; interpolation values are midpoints of previously seen range, not out-of-range. Interpret as targeted canonical property model can discover the **specified source distribution law** with equal-budget controls; not native phenotype and not proof general real-world knowledge. V6 broad chart failed same type of conditional law; targeted modeling removes unrelated role/path/display nuisance and directly comparable actual per-map storage, but panels and dimensions differ, so not an equal-energy head-to-head. 
All 9 worlds: allocated experimental maps728 FP64 bytes each (shared/local/matched/2-bank maps), active208(local),104(global),0(null). 4608 train source strings,3456 held source strings, **17280 held source ×5 mode sidecar receipts**, all exact stock q; no actual native queries, reads, writes, learning ticks or EOS. 9/9 snapshot verification. Full source/measurement receipts, actual coefficients, per-case observed facts/prediction/residual and digest in deterministic gzip v7_property_receipts.json.gz; aggregate metrics and prior label audit v7_property_result.json. 

## Reproduce / state
18/18 CPU unit tests passed 8.413s: source-family and genuine held core collision assertions, independent role/query, ontology target provenance, hidden qualifier protocol, all positive/global/null laws including variants, independent source windows+dedup/group leakage, exact stock sidecar, bounded residual, unknown category/ref/range abstention, tamper rejection, compact gate and exact direction norm/sham, reject imported law coefficients, actual source-only property residual stays separate. Not native training. Exact source/tokenizer/control receipts:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_crossed_v7.py test_property_bridge_v7.py test_compact_v7.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v7.py --repo ../../.. --panel v7_panel_result.json --summary v7_property_result.json --full v7_property_receipts.json.gz
# Python with native regex dependency; cached exact public GPT2 assets:
python3 audit_compact_bpe.py --repo ../../.. --assets <gpt2-vocab-and-merges-dir> --out v7_compact_result.json
sha256sum -c V7_SHA256SUMS
```
Code V7 frozen for independent root G5b. No main / HMCE peer branch modifications; only Blue candidate files. 
