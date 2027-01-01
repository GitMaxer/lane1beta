# PURPLE — локальная условная коррекция TT-law с независимым удержанием (волна 11)

## Цель и граница

Actual Wave10 source-complete incremental tape позволяет обновлять
только affected feature dataset. Но новая semantic root в этом признаке
до сих пор требует полного refit. Здесь проверяем: может ли маленькая
локальная TT core correction сохранить старую law **точно вне области
изменения** и освоить реально изменённый условный механизм внутри,
не смешивая hypothesis с acquired facts. Если изменение не локально
или не имеет переносимого закона, не насилуем local TT.

Detached actual HKB KnowledgeBody, immutable Atlas receipts, exact
chain samples/Pin proofs, Hybrid512 recovered prefix; синтетические
свежие миры с преднамеренно заданным drift. Не native Ziwago,
не доказательство речи/EOS или биологии, не default/runtime.

## Механизм

* Fit-only domain inference: сравниваются exact old/new scalar α
  sufficient statistics **только fit cells** после реальных source
  revisions. Из объявленного семейства одно- или двухосевых
  Cartesian domains выбирается smallest contamination of unchanged
  fit samples, then volume, then deterministic tie. Нет held или cal
  targets в выборе домена. При global changed fit support нет
  искусственно объявленного локального блока.
* **Protected receipt proof**: сохраняется оригинальная immutable
  feature tree root (Wave10). Проверяем, что её semantic/provenance
  SHA равны exact admitted old law. Из original/current tree независимо
  извлекаются все fit+cal samples вне fit-derived domain: cell,
  partition, alpha.hex и chain receipt proof. Они обязаны совпасть
  точно. Protected receipt proof digest закреплён в самом local
  PatchSpec. Same-value source Pin revision вне domain ломает
  compatibility proof; математической близости недостаточно.
* Single-axis correction: остальные TT cores заморожены. Для каждого
  допустимого значения изменяемой core axis решаем маленькую
  линейную задачу по actual new fit observations внутри domain:
  `alpha - 0.5 = L · G_axis(symbol) · R`, old L/R из остальных cores.
  При block==одна constraint этой axis — **direct patched TT Spec**:
  immutable unchanged core blobs shared exactly, не хранится вторая
  base model. Для conditional two-axis block — base Spec плюс только
  реально изменённые core slices и compact support bit masks;
  patch действует исключительно внутри fit-derived domain.
  Все 6 возможных correction axes проверяются независимым cal,
  не заучивается oracle axis.
* Дополнительно local residual TT, local residual pairwise rule,
  bounded nearest memo, sparse exact fit exceptions (unseen cell
  abstain), full affected-feature TT cold/warm с исходным rank search.
  Local residual model предсказывает difference относительно old
  alpha в domain; вне блока baseline exact. Никаких numeric
  target fields или acquired fact substitutions.
* Все модели имеют per-law **4096 B** retained metadata+parameters
  cap и 30M deterministic least-square-equivalent work ceiling per
  family. Actual elapsed, work estimates and scratch peak separately.
  Baseline law Spec immutable и не считается valid после source change,
  только initialization/retention proof. Кандидат допускается заново
  под Wave10 current semantic/provenance roots/version. Независимые
  **inside cal и outside cal** каждое требуют MAE≤.008,max≤.035,
  finite valid alpha; outside max change старого допуска ≤1e-6.
  Bitwise unchanged outside предпочтительный критерий, затем work,
  heap. Если внутри ничего не проходит, отдельный scoped law возвращает
  старую exact hypothesis только вне проверенного изменённого блока,
  abstain внутри. Эта partial domain явно encoded, cal не объявляется
  полной. No held outcomes in block/axis/rank/model selection.
* Actual source fields always override hypothesis on witnessed target;
  exact local fit memo cannot generalize unseen held cells and не
  получает fact status. When target acquired/revoked, source-history
  tombstone blocks hypothetical fallback. Unrelated feature Law
  remains exact capability only if its semantic AND provenance root/
  version unchanged. Shared source revision with same α requires
  explicit rebind of same immutable Spec under new Pin proof.

## Fresh actual drift panels

Four independent worlds 274201/274203 simple context slice, 274207
conditional phase∈{0,1} × role=1 block, 274211 random alpha inside context
block. Wave9 six-axis three-event histories, 480 fit +128 independent cal
chains /3648 initial calibration receipts per world,192 held source-disjoint
prefix/truth requests. True drift produced by actual new source revisions:
context-specific generator matrix rotation (simple slice), matrix
rotation conditional on phase+role (same low-rank compositional
structure inside but discontinuous gating), random unrelated alpha
for negative drift. Same prior prefix remains actual source witness.
Feature17 actual pairwise source field is absent from changed sample
domain (no hidden shared source dependence), hence independent rule Law
can retain **exact capability identity** despite feature8 source changes.
Feature27 random law and 35 arbitrary geometry remain rejected; no
promoting them to facts.

Held truth target new revisions only after all law models are selected.
Actual prefix owner recovered through HKB M, not source expected
values substituted after interference. Exact role/context/time cell
and source geometry unchanged outside domain. Source-complete tape
roots checked against fresh full collect/cold rebuild after drift,
revoke, restore. Four actual drift batches total 1156 source receipt
mutations; four source support revokes; 1156 actual receipt restorations.
Independent global control below adds 1216 actual source revisions.

### Independent calibration and candidate work

| Fresh world / method | Cal inside MAE | Outside exact cal | Fit work | Actual model heap | Admit |
|---|---:|---:|---:|---:|---|
| 274201 full cold TT | 1.84e-8 | 0/100 (Δmax4.02e-8) | 2 350 080 |3067B|yes|
| 274201 full warm TT | 2.58e-8 | 0/100 (Δmax6.58e-8) | 1 935 360 |3067B|yes|
| 274201 local direct slice | **7.97e-9** | **100/100** | **8 352** |3380B|**yes**|
| 274203 full cold TT | 1.82e-8 |0/94 (Δmax3.94e-8)|2 211 840|3067B|yes|
| 274203 full warm TT | 1.82e-8 |0/94 (Δmax3.94e-8)|2 004 480|3067B|yes|
| 274203 local direct slice | **5.03e-9** | **94/94** | **7 704** |3380B|**yes**|
| 274207 full cold/warm | .1204 |0/97 (Δmax.2705)|29 710 080 each|—|no|
| 274207 conditional local slice | **9.05e-9** | **97/97** | **7 776** |3851B|**yes**|
| 274207 local residual TT |1.36e-7|97/97|1 230 336|over cap|no|
| 274211 random full cold/warm|.2595|0/85 (Δmax.0189)|29 710 080 each|—|no|
| 274211 random local slice|.2471|85/85|7992|—|no|
| 274211 scoped old outside|abstain|**85/85**|0|3606B|**partial only**|

Local rule/memo/exact-memo failed independent inside cal in all four
(the exact memo does not predict unseen cal cells; nearest/conditional
rule approximate inadequately). Local residual TT failed simple slices
and random; conditional residual scientifically passed cal but exceeded
4KiB actual total model heap. Direct local slice selected for two
single-axis and one conditional world; scope-abstain for random.
Simple slice local 232–260× lower deterministic LS work than full warm,
but slightly **larger** law heap (3380 vs3067 B); no retained RAM win.
Local direct packed wire1148B vs full1051–1052; conditional1331B.
Shared execution timings local slice4–8ms untraced fit/cal attempts
(excludes common source/protected-proof work), full refit much more;
work count not exact FLOPS or native latency. Preliminary composite
local core method had an actual 4KiB budget refusal despite numerical
success; direct changed-core byte storage and compact support encoding
were necessary, not a bypass of memory cap.

**Exact protected receipt samples** per local law: fit/cal
364/100,373/94,372/97,369/85. Independent protected outside proof
derived directly from original cold-admitted feature root and current
source-complete tape. Changing a protected actual receipt to same
semantic value but new Pin is refused; proof cannot be established
from caller-declared block alone. Retention test bound domain and
immutable patch through new Law certificate.

### Held actual HKB hypotheses

| World | Affected held hypotheses near-exact | Outside held near-exact | Abstain affected |
|---|---:|---:|---:|
|274201 slice|60/60|132/132|0|
|274203 slice|49/49|143/143|0|
|274207 conditional|48/48|144/144|0|
|274211 random|0|137/137|55/55|

**713/713 predicted feature8 held fields near-exact**, 55 correct
refusals of random drift. Max predicted triangle error <4e-8.
Three structured worlds 576/576. Actual model source proof uses
verified prefix M and exact prefix receipts, no inferred target receipt,
level or execution permission. Held rule feature17 exact **556/556**
outside actual source footprint and unavailable within missing feature
domain (212 refused); original unrelated Rule capability object exact
current throughout updates/revoke/restore. Random/arb features27/35
**1536/1536 refused**; random semantic root unchanged despite actual
receipt provenance revisions, no automatic low-rank promotion.

After an actual changed fit target red receipt revoke in each world,
old conditional capability stale, independent cal retention and
source tape repeat, selected local-slice/scope refit remains valid
(8280/7632/7704 LS work for local, 0 scope); same held truths reused
as retention check, not extra independent samples. Full source
restoration via next genuine receipt revision (including revoked
source re-acquisition) restores original exact semantic root,
new provenance/version prevents old capability revival; explicit
same immutable Spec rebind, unrelated rule remains exact original
Law object. Held target exception acquired exact current fact and
after both source revokes tombstone refuses hypothetical fallback in
all four; no action permit.

## Global structured drift: full refit is stronger/necessary

Independent fresh 274307, all 608 actual chains target revised
(1216 actual source receipt revisions). Generator changes two
high-order axes globally, no bounded one/two-axis fit-only domain.
Correct local-domain **refusal**; old held alpha MAE .2504.
Full affected-feature rank2 cold and warm pass independent cal
MAE~1.3e-8/max<4.9e-8. Warm 1 935 360 LS work vs cold2 073 600;
192/192 actual held hypotheses near-exact max triangle1.92e-8.
No unaffected feature8 subset falsely claimed. Rule feature17 shares
these actual source receipts: unchanged semantic data but new Pin
provenance, explicit same Spec rebind required (not old capability
identity). Full source tape exact parity retained. This is a genuine
counterexample to universal local correction, not a failure of law
admission.

## Memory / compute scratch including protected proof

Independent fresh 274221 actual slice drift, local protected fit363/cal96.
Retained old feature tree pointer is needed during admission to compare
old/current receipt subset, so account path-copy extra old tree nodes
and old Law rather than treating proof free:

* common actual source Gate+tape heap48 107 660 B;
* retained old dual-root extra beyond shared current tree **162 591 B**;
  old Law additional2086B, old/new fit+cal extraction arrays68 096B.
* Exact protected proof verification traced peak298 892 B, ~14.67ms
  under trace. Temporary source digest/sample descriptor comparison,
  not duplicate raw facts, common to local/full retention checks.
* Full warm TT selection1 866 240 LS work, traced scratch89 145 B,
  traced wall622.45ms; six local correction axis attempts8424 LS work,
  traced scratch22 926 B, wall10.38ms (3 axes admitted). Shared
  protected proof overhead means not all end-to-end benefit equals
  core-fit work ratio. Tracemalloc not RSS/native BLAS workspace;
  timings from independent scratch not wall-time guarantees.

Retained new models include metadata, proof digest and actual
admission certificate. Conditional patch stores original immutable
base and updated axis slices under cap (not duplicate whole HKB
source or target training arrays). Old proof tree can be discarded
after admission if no rollback/rebind research requirement; current
admitted model stores protected proof digest, not a hidden old sample
cache. No whole-system memory compression claim.

## Regression suite and disposition

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest \
experiments.knowledge_core_unification.purple_hkb_local_tt_jan01.test_patch`

**4/4**: direct core exact outside byte/object retention; conditional
gated core exact outside; scoped abstain; actual protected receipt
proof rejects forged prior root and same-value independent outside Pin
revision. Full end-to-end source/drift/revoke/restore/held/exception
assertions in raw benchmark. No held tuning; block schema, allowed
six axes and synthetic mixture law class are predeclared, not evidence
of arbitrary natural/bio law discovery.

Keep detached research candidate. Local single-axis direct TT slice
and conditional core patch are promising for source-qualified
structured drift with truly unchanged outside-domain receipts;
full refit when no such independent protected domain exists,
and scope refusal when new domain not learnable. Next direction:
sequential disjoint patch accumulation with exact composition/scope
proof and bounded compact patch/rule budget, conflict handling and
automatic safe consolidation, no unbounded old Specs or target caches.
Native integration requires separate real organism causal tests.
No inferred law can create an acquired source fact or action permit.

Raw results_final.jsonl, results_global.json, results_scratch.json.
Run python -m experiments.knowledge_core_unification.purple_hkb_local_tt_jan01.bench,
...global_control, ...scratch, ...verify_results with
OPENBLAS_NUM_THREADS=1, PYTHONDONTWRITEBYTECODE=1.
