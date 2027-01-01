# P66 — адаптивный локальный teacher-credit по глобальному конкуренту: механическая проверка и строгий отказ

**Результат:** один новый диагностический эксперимент над архивными actual native W/read/scores из P59 (seed2963), 48 независимых *контрфактических одношаговых позиций одной stock-траектории*. Не новое обучение, не новые физиологические тики или owners. Правильность учителя оценивается post-write на том же зафиксированном физическом read, не свободный ответ. Все 48 имеют **ноль права на новое экспериментальное действие**. Runtime/default не меняются.

## Идея и отличие от P57

[AdaptHD](https://si2.epfl.ch/~demichel/publications/archive/2019/BioCAS_AdaptHD.pdf) (#71) адаптирует supervised prototype updates через difference similarity / историю ошибок, [RefineHD](https://easychair.org/publications/preprint/KXFB/open) (#565) — top-2 similarity и порог слабых правильных примеров; в печатном Alg.3 preprint неоднозначная ветка, поэтому не копируем её буквально. [Training a HDC Classifier Using a Threshold on Its Confidence](https://doi.org/10.1162/neco_a_01618) (#672) подчёркивает: порог на confidence меняет компромисс, при слишком большом пороге качество падает; cosine margin не probability. Это supervised HDC prototype studies, не доказательство native synaptic learning. P57 уже проверял detached synthetic fixture с фиксированным ограничением target−EOS; P66 впервые применяет адаптивную **глобальную** teacher rival direction к архиву фактических native W/CE/read на всех ONSET/STOP. Принцип не повышать всегда силу update, а при слабом текущем правильном score изменить направление в ограниченном угле, сохранив дозу и предыдущие observation anchors.

Для target t, истинного strongest rival r (все 50,257 токенов, EOS включён; target исключён), g = s_t − s_r:
- u = e_CE / ||e_CE||, q=(unit_t−unit_r)/√2, z=unit(q−(q·u)u).
- θ = min(.35 × clip((.25−g)/1.25, 0,1), acos(q·u)), заранее фиксированные диагностические константы, не подогнанные к held results.
- e_candidate = ||e_CE||(cosθ·u + sinθ·z), same-norm sham on unrelated deterministic 8 column IDs, tangent orthogonal to u, zero-sum. Support excludes target, current rival, EOS and prior-anchor labels. At genuine high margin θ=0, protected CE/candidate/sham same direction.
- y = x−projection_span(previous four distinct source×phase reads, excludes current source); renormalize y to ||x||. If fraction of residual <.05, refuse protected mechanical proposal (observed anchors can't coexist at fixed norm). Older reads are selected chronologically without held/correctness tuning; not learned A knowledge.
- Actual pinned native SGD `_update_projector` each alternative uses independent **same actual pre-W** private matrix clone, same gain and no decay. Compare unprotected stock, protected CE, protected adaptive margin, protected equal-angle sham. Per-position actual FP32 W-path match within relative 2e−5 against measured stock norm; up to three deterministic attempts adjusting gain by target/measured norm capped ±5% (never using semantic outcomes). Then discard every alternate W. Only archived original stock update advances the W chain.

The global rival can be EOS on ONSET (content target) or content on STOP (actual EOS target, observed exact prefix). Global rival selected over **all** logits before the write; after write recompute global and other non-EOS rival over entire 50,257 (same rival coefficient alone not used as result). Ties/missing events are distinct. Read-only actual score vector checks all 50,257 coordinates: exact raw SHA, torch read@W equality, full winner/ranks and score margins. Post-write full score SHA and all-prior-anchor max coordinate drift and winner changes computed using actual stored read vectors. No logits or target into free inference.

## 1. P59 authority and actual evidence: 0/48 admissible proposals

P59 independent audit verifies exact native stock W updates and full-score vectors all48, same wave observations and 40 native free behavior/score/tick panels, **but fails strict full owner digest equality on 22 held/negative observations** (`FAIL_UNLOCALIZED_POST_OWNER_DIGEST`). A1 exact **0/16**, no acquired A owner. P66 accepts this as actual-W diagnostic only, never a proof of strict owner equivalence.

Pinned teacher archive, initial W, capture output/wave records and independent P59 AUDIT SHA256 in `replay_p59.py`. Join each actual teacher by source identity, registry cue occurrence/context/epoch, operation, raw source SHA and BPE IDs, actual pair ID/position, physical score digest, teacher prefix and W_before/W_after. P59 live hook established current cue/context and selected source **object** during legitimate ordinary stock training. Source selection for all24 lessons before teacher has source_proposal=true/object_issued=true, but row=None/authority=false; all48 apical trace status=no_authority and transport source_authority=false. Actual CA3 storage after learning APPEND8/MERGE16 and 15 unique/9 ambiguous postwrite trace records, including eventual fact statuses, cannot retrospectively authorize selection. Do not copy postwrite row/epoch or fact ID to a pre-teacher slot.

Conservative experimental gate for authenticated receipt joins in teacher scope only:
- FREE/unknown scope denied before touching target. NO_EVENT denied; missing score/invalid phase-prefix denied separately. Wrong/stale teacher source denied. ONSET requires observed non-EOS target and empty prefix; STOP requires EOS at position1 and actual teacher prefix matching ONSET's target.
- Current authorized selected row and matching selected fact row/source/epoch, current teacher/selected source identity; strict full owner parity and actual acquired A gate required. **All48 denied**, each has rowless ordinary-stock-only, selected-fact unavailable, selected epoch uncertified, strict owner parity uncertified, acquired A unqualified. This is not a defect in ordinary rowless stock enrollment: P66 deliberately demands stricter authority for novel experimental treatment.
- The guard only qualifies a detached proposal conditional on externally verified live provenance, not a live authentication mechanism. New/unknown prospective inputs in runtime are not touched.

## 2. Mechanical-only result on actual W snapshots

Original stock exact pre/post SHA advancement 48/48; full score bytes exact 48/48; all inputs immutable including privately mapped initial W. All 48 scored (24 ONSET,24 STOP). ONSET all 0/24 correct before write, EOS global rival 22/24; STOP pre-winner correct 21/24. Every alternative is inadmissible in live experiment regardless of mechanical outcome.

Protected projection residual fraction ONSET .158…1, STOP .087…1; no protected-nullspace refusal in this cohort. First lesson's two positions have no previous independent source anchor. 23 ONSET +23 STOP positions have prior anchors, at most four prior observed read rows. Same requested norm and all48/48 actual applied-dose matches for each arm on shared positions (48×4=192 actual rank-one native writer computations, of which 48 reproduce stock; **144 detached alternate updates**, no new physical training). All accepted on first dose attempt; max relative per-row dose mismatch 3.965×10⁻⁶; actual phase sum mismatch below specified relative bound. Exact path budget comparison does not imply same W/gradient/physiology.

| Phase / mechanical arm | actual sum FP32 W path | post teacher-correct /24 | median global margin improvement | max prior-anchor drift over full logits |
|---|---:|---:|---:|---:|
| ONSET stock |9.215490|3|.799935|.763161|
| ONSET protected CE|9.215486|2|.478392|1.049e−5|
| ONSET adaptive|9.215516|2|.563689|1.240e−5|
| ONSET angle sham|9.215470|2|.449387|1.240e−5|
| STOP stock|8.646068|24|.748373|.786384|
| STOP protected CE|8.646064|23|.423863|8.583e−6|
| STOP adaptive|8.646065|23|.423863|8.583e−6|
| STOP angle sham|8.646063|23|.423863|8.583e−6|

ONSET turns24/24 (.1194… .35 rad), STOP 3/24 (others high-gap); no exact preservation claim: anchor drift is tiny but not byte-exact. Prior observation anchor winner changes stock2 ONSET /3 STOP, all projected arms0. Since prior reads are not acquired A and their targets were previously taught, protection is only algebraic current-W preservation at those stored reads. Stock unprotected has higher immediate margin/winners but larger anchor disturbance; can't choose by a single scalar.

**Critical result:** candidate’s recomputed global margin improved strictly vs BOTH protected CE and matched-angle sham in 24 ONSET +3 STOP, no global worse case. But **zero additional teacher winners** against either protected control; 2/24 ONSET and 23/24 STOP unchanged. For ONSET actual non-EOS margin becomes worse in **22/24 vs protected CE and 21/24 vs sham** (22/24 had EOS as global competitor); two ONSET target−EOS margins worsen vs both controls (non-EOS global rival). Three ONSET global rivals switch after write. Mechanism focuses the current strongest opponent at the expense of the next opponent, not semantic acquisition. Aggregate STOP median improvement unchanged (21 high-gap controls equal). This is a more nuanced negative result than a single target-vs-EOS metric; no promotion.

## 3. Next decision (prospective)

Do not run a broader adaptive angle/threshold sweep or activate in native learning from this evidence. First qualify fresh independent A owner and exact current fact/source/owner/phase authorization. Then predeclare a single constrained target-vs-EOS AND target-vs-strongest-content rival rule, rather than a heuristic strengthening one competitor. Demand actual post-W global competition, retain old full answers, acquire unseen held compositions and learned EOS, no unauthorized outputs; if constraints infeasible at same actual dose, do not change gate to force admission. Need a real paired native owner with source/phase controls; candidate shadow math cannot establish acquisition. No GPU/runtime changes.

## Reproduction

Use P59's `reproduce.sh` (Purple `purple_teacher_receipts_v59` or its exact published directory) to reconstruct teacher archive/initial W and P59 diagnostic AUDIT; P66 consumed the original complete local raw generated by P59. P59 publishes compact all48 audit and first two raw samples, not all100MB W+18MB archive in P66. **Exact original file pins are required**; if repeat changes file metadata or owner digest, this analysis fails closed and cannot claim same data. The P59 runtime is common `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` native writer byte-equivalent to earlier common `4b3c39f0d51390fadbec9e7b0521d6777ab43c61`; source SHA `42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8`. CPU Torch2.6.0; use pinned runtime module PYTHONPATH as P59 script. With same raw and audit:
```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 python replay_p59.py /path/to/p59/raw /path/to/p59/AUDIT.json --out replay.json
cmp replay.json RESULTS.json
P59_RAW_DIR=/path/to/p59/raw P59_AUDIT=/path/to/p59/AUDIT.json \
 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_credit
```
18/18 tests, including wrong/source/row/fact/epoch/current owner/unknown/eventless/invalid-prefix/free-scope refusal, full actual 50,257 rival and detached fixture executing pinned native writer, protected projection refusal and dose failure tests. Initial test comparing float32 norm reduction to 6 decimal places failed (reduction accumulation difference ≈1.73e−6), corrected to exact float64 norm definition used by proposal, not relaxed outcomes. P59 archive authority test independently read all 48. Replay SHA in manifest; no source archive duplicated. 
