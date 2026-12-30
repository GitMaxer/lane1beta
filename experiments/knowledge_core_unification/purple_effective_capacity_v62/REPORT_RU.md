# P62 — эффективная размерность фактических блоков, хвост коллизий и калибровка конкурентного отрыва

**Два независимых по задаче анализа существующих native receipts и detached тесты.** Никакого нового обучения, нового физического owner, вмешательства в считывание или runtime/default. Common Wave11 `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` сверена.

## Зачем, что нового относительно Wave11

- В архивной работе #537 [Properties of numeric codes for the scheme of random subspaces RSC](https://www.academia.edu/32098905/Properties_of_Numeric_Codes_for_the_Scheme_of_Random_Subspaces_RSC) разреженность и условная выборка подпространств мотивируют измерить реально задействованные координаты.
- #598 [Semantics in High-Dimensional Space](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2021.698809/full) предупреждает: угол теряет информацию о длине, близость не транзитивна, центроид не автоматически сохраняет смысл.
- #71 [AdaptHD](https://si2.epfl.ch/~demichel/publications/archive/2019/BioCAS_AdaptHD.pdf) и #565 [RefineHD](https://easychair.org/publications/preprint/KXFB/open) мотивируют отрыв до сильнейшего соперника, а не произвольное усиление всех ответов. Их обучение классификатора не переносится автоматически в рекуррентный SLL.

Blue Capacity DEEP_PATH уже испытывает фиксированные same-source операторы при миллиардах численных сравнений; R15/R16 уже проверяют реальный support/rank семейства и точность компиляции strict margin. Wave38 проверяет actual read для внешней calibration/teacher-forced legal alternatives. P49 проверяет четырёхклеточный interaction contrast. P62 **не повторяет** ни endpoint stress, ни sparse support, ни affine compatibility: измеряет спектр и хвосты *наблюдавшихся native first input/read*, затем независимо тестирует простое posthoc confidence правило по глобальному top-two gap с одновременным разбиением по seed-owner и целой смысловой группе.

`capacity.py`:
1. Унитарные строки U = x/||x|| для ненулевых observed vectors, eigenvalues λ of UUᵀ (SVD): PR = (Σλ)²/Σλ². Отдельно centered raw row spectrum PR, длины, zero norms. PR≤min(n,D) (центрированный≤min(n−1,D)); n/PR — **описательная нагрузка наблюдаемой выборки**, не число addressable concepts, не HDC theorem. Пустая/нулевая геометрия PR=0, cosine unavailable, missing events не превращены в нули.
2. Same/different identity-label cosine pairs, хвосты ≥.95/.99 (фиксированные диагностические, не authority), max/p95, exact numerical aliases, nearest same-label minus strongest different-label cosine. Наличие равных уголков при разных нормах не равно байтовому алиасу. Отдельные группы одного physical owner/arm/seam, без межсостояний в одной матрице.
3. Full global 50,257 logits: gap = score(actual winner) − max(other token including EOS). Ties не принимаются. Истинный label используется только posthoc: target-vs-EOS и target-vs-strongest other non-EOS. Отдельно eventless, score unavailable, premature EOS, content wrong, correct first incomplete, complete exact native EOS. Глобальный gap не является probabilistic confidence, не даёт разрешения источника и не управляет организмом.
4. Групповое fit/held-разбиение требует disjoint owner clusters и disjoint conjunction keys simultaneously; дубликаты/повтор источника исключаются. Граница на fit не подгоняется по held; фиксированная сетка 0,.01,.05,.1,.25,.5,1,2,4,8. Выбирается минимальная граница с max accepted fit cases, zero wrong fit, покрытием ≥2 owners и ≥2 целых label groups; при отсутствии такого кандидата все отказы в **оценочном фильтре**, не новое поведение Ziwago. Никакого inference gate.

## 1. G11 — реальный архив (3 seed, 4 arms, 96 post queries)

[Common G11](https://github.com/GitMaxer/lane1beta/tree/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/experiments/knowledge_core_unification/blue_g11) exact pins 4013/4019/4027. Из git shards воспроизведены три SHA (см. `audit_g11.py`), manifest, lines, terminal restoration. Выбраны все 8 post cases/arm: 4 **видимых literal colors**, шаблон train0 и held2. Это не скрытая роль и не автономное формирование знания. Все 182 decision vectors 50,257 проверены по raw SHA/finite/shape (172 eventful score vectors); среди first 86 eventful/96. 10 first eventless остаются unavailable для decoder/read. Проверены действительные prefix/selection/EOS chains и expected exact, raw query/source literal SHA/BPE join; read 516D именно с native feature hash. Выполнены 108 owner×arm×seam расчётов, включая точную раскладку actual read [64 afferent,64 history,256 binding,128 population,4 rates] из pinned [coincidence_sll.py](https://github.com/GitMaxer/lane1beta/blob/4b3c39f0d51390fadbec9e7b0521d6777ab43c61/ziwago/cognition/language/coincidence_sll.py).

| arm | CA3 different color cosine≥.99 (exact cross alias same count) | Read cosine≥.99 | Read unit PR min…max | Nonpositive nearest same−diff read |
|---|---:|---:|---:|---:|
| stock | 8/72 | 4/36 | 1.000…1.479 | 10/14 |
| key | 8/72 | 8/60 | 1.205…1.779 | 13/22 |
| source | **0/72** | **0/72** | 1.391…1.984 | 8/24 |
| common sham | 8/72 | 8/72 | 1.343…1.802 | 12/24 |

Different denominators are actual event availability and angular comparisons; don't interpret missing stock rows as fewer collisions. Exact aliases evaluated independently even for zero-norm coordinates. Source-cue visible-color answers 24/24 but normalized whole read PR only 1.39–1.98 across these small panels; centered raw read PR 2.57–3.85. **Low sample PR does not imply insufficient global D or failed decoding.** The source direction resolves high-cosine cross-color pairs at whole read and 256D binding block (0/72), while population block remains 72/72 different-color cosine≥.99 and rates 66/72; population PR≈1.001–1.005. 8/24 angular nearest-class gaps still nonpositive with all answers correct. Therefore neither whole-read PR nor closest cosine alone is a reliable functional gate; need actual downstream learned score competition and norm-aware blocks. Alternative causal explanations remain open because separately learned arm states differ.

### Content: global strongest-rival vs EOS

All 16 wrong-control eventful first decisions (stock 4, key 6, sham 6) had **positive target−EOS but negative target−strongest other non-EOS**. These are actual scores, not detached analogies. EOS suppression cannot make these intended content winners.

Observed first gap distribution (posthoc all cases; not threshold fitting):

| Arm | Correct exact n/24; eventless | Global top2 gap exact min/median/max | wrong n; min/median/max |
|---|---|---|---|
| stock | 12; 8 | .0768/1.2087/1.8090 | 4; .0768/.1629/.3105 |
| key | 16; 2 | .0010/1.1022/2.0999 | 6; .0010/.3189/.8362 |
| source | 24; 0 | .4809/1.2917/2.5228 | 0; n/a |
| common sham | 18; 0 | .0179/1.3916/2.0202 | 6; .0179/.1085/.6262 |

Actual global gap overlaps between right/wrong in controls. Means or ranks restricted to known target words would hide this undercoverage.

### Group-isolated calibration diagnostic (not a statistical guarantee)

Frozen fit = seeds4013/4019 × whole visible-color groups tan/red; held = seed4027 × whole blue/pink groups. Both template variants for each color stay together. This split excludes owner/color cross cells (12/24 per arm), gives fit8/held4, fully disjoint literal source SHA and owner **clusters**, not merely token-row split. These colors were seen by the trained organism; **held from calibrator is not unseen semantic training conjunction**. Single chosen retrospective split, not prospective independent replication. Controls fail fit admissibility: zero threshold accepted (no candidate simultaneously avoids errors while covering both entire label groups and both owners). Source accepts all 8 fit at grid threshold 0 (strict positive gap) and 4/4 held exact; this does not demonstrate learned confidence calibration since fit contains no mistakes. One held seed is nowhere near a risk target. The output's explicitly optimistic idealized zero-owner-failure upper bound .95 at one held owner (fit n=2 gives .776, **selection makes fit not an inferential bound**). Never count 4 repeated held prompts or 12 geometry groups as independent organism trials. No probabilistic confidence/release claim.

## 2. P52 — actual first physical inputs and supplied roles (single seed, 3 arms)

Pinned [P52 original raw_final](https://github.com/GitMaxer/lane1beta/tree/c55d730091d62a6616d0517c0dbd3b999b248468/experiments/knowledge_core_unification/purple_hdvsa_trajectory_v52/raw_final) exact decompressed SHA for repeat/context/sham in `audit_p52.py`. 48 A6 first input receipts, 5 actual vectors (native_mesh, transported, transmitted, context_residual, actual_presented), 45 arm×field×label-set spectra: giver target labels, receiver target labels, combined role×target. No cross-arm owner mixing. Actual physical input exists even if downstream decision is eventless; read/score calibration not attempted in absence of source score bytes and independent seed split. Supplied roles not evidence autonomous parsing. All 48 first transport receipts `source_authority=false`, `target_input=false`, proposal applied; therefore this is input geometry, not an authorized-memory mechanism. Template target labels used by posthoc evaluator only.

| Combined role×target, each arm 16 inputs | repeat | context | sham |
|---|---:|---:|---:|
| native_mesh raw cross-label aliases /112 | 8 |8|8|
| actual presented raw cross-label aliases /112 |0|0|0|
| presented different-label cosine≥.99 /112 |8|7|8|
| presented unit PR |1.794|1.794|1.794|
| same−different nonpositive nearest /16 |16|16|16|
| giver presented cosine≥.99 /24 |4|3|4|
| receiver presented cosine≥.99 /24 |4|4|4|
| first eventful /16 |6|16|6|
| exact native EOS /16 |3|8|3|

All cross-label raw aliases gone by physical presented vectors in every arm, nearly unchanged effective dimensions and nearest group ambiguity. Context improves physical availability in original run, not conditional correctness (3/6=8/16=.5). No evidence that it changes role/factor geometry enough to uniquely resolve competing content. A6 owners/dose differ; no attribution of effect to training trajectory alone. This is diagnostic anti-overclaim, not a new improvement or support for further rotations.

## 3. Decision for next research

Do not blindly expand D or gate by cosine/margin alone. Locate which *actual* source/factor block carries distinctions and whether they survive to full-vocabulary competitor; measure strongest wrong lexical (old/new/unknown) separately from EOS. Keep angular/norm/PR/role grouping diagnostic; use actual retained old answers and new held owner/conjunction exact as success. Preregister larger independent acquired owners + genuinely unseen role×filler compositions; measure eventful availability, source authority, joint retention and negative behavior. Calibrate only on authorized historical fit owners using entire composition families; evaluate on disjoint untouched owners and families, require sufficient independent owners before estimating risk. A read-only global margin failure may motivate a bounded teacher-side local credit candidate using existing controls, but no threshold change or treatment before independent validation.

## Reproduction and limits

From checkout with exact pinned git objects:
```bash
python experiments/knowledge_core_unification/purple_hdvsa_contrast_v49/fetch_g11.py /path/to/repo /path/to/g11Raw
mkdir -p /path/to/p52Raw
for arm in repeat context sham; do
  git -C /path/to/repo show c55d730091d62a6616d0517c0dbd3b999b248468:experiments/knowledge_core_unification/purple_hdvsa_trajectory_v52/raw_final/$arm.json.gz > /path/to/p52Raw/$arm.json.gz
done
# within this P62 directory:
OPENBLAS_NUM_THREADS=1 python audit_g11.py /path/to/g11Raw --out local-g11.json
OPENBLAS_NUM_THREADS=1 python audit_p52.py /path/to/p52Raw --out local-p52.json
cmp local-g11.json RESULTS.json
cmp local-p52.json ROLE_RESULTS.json
G11_RAW_DIR=/path/to/g11Raw P52_RAW_DIR=/path/to/p52Raw OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_capacity
```

18/18 tests passed: 15 detached cases against malformed receipts/synthetic algebra and grouping/fit-leakage/score invariants; 3 native archive adapter tests (actual raw receipts with tampered-byte negative control). Numpy 2.3.5; deterministic JSON on same numeric environment, use tolerance for tiny SVD roundoff across BLAS implementations. Actual primary raw archive SHA verified, native runtime not run here. 144 total query receipts, 153 geometry panels, no new physical ticks. No data copied from raw archive into repo, only aggregate metric tables and posthoc first-score margins extracted from native evidence. Results JSON also includes true first source/owner grouping and per-arm fit-grid diagnostics. No main/common modification.
