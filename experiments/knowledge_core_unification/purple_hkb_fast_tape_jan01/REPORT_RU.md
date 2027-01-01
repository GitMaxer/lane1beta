# PURPLE — source-complete incremental fast chain/feature tape (волна 10)

**Изолированный механизм fast/deep consolidation для Wave9 law**, на
настоящем KnowledgeBody с authenticated immutable Atlas delta из Wave8,
precise owner mutation guard Wave7 и actual HKB 512D held read. Не native
Ziwago, не изменение M geometry/runtime, не обучение Θ, не внешний
подписанный источник и не допуск действия. Synthetic independent
relational histories, exact Fit/Cal/held separation.

## Что стало локальным

Wave9 full collect заново квалифицировал весь источник после каждой
source acquisition/revision/revoke и пинил весь owner epoch. Это
консервативно, но не нужно инвалидировать закон, который не зависит
от изменённых источников.

### Source-complete fast tape

- TapeGate (gate.py) использует actual KnowledgeBody.write/revoke,
  revision CAS и exact typed Pin/Entry/Evidence. Wave8 DeltaAudit проверяет
  внутренний source receipt и независимые path-copy roots;
  Wave7 precise mutation authorization защищает actual owner keys.
  Source state, compact independent incidence и tape обновляются одной
  managed transaction; ошибка/cross-split leakage/duplicate cell
  восстанавливает точные old Atlas State/Delta, owner refs/journal,
  tape maps, dual roots, feature versions и token. Не используется
  caller-declared touched/diff.
- Tape (tape.py) хранит event stamps (ссылку на фактическую immutable
  parsed Observation row, exact current Pin refs, source groups),
  qualified temporal prefix index и обратный need-consumer index,
  entity/group fit-cal counts, chain/cell directory. Не повторяет raw
  источники, before/after triangle weights или target fact M.
  Derived sample — scalar alpha достаточной статистики конкретного
  признака и source receipt digest цепочки. Cell grid 2048 и actual
  Atlas source limits ограничивают объём tapes; duplicate cells не
  допускаются этой экспериментальной learning partition.
- Affected events получаются из действительных old/new source rows.
  **Важное усиление:** фактическая HKB qualification зависит также от
  других event IDs, которые конкурируют в том же ordered posting route.
  Поэтому переаттестуются прямые changed IDs плюс current co-posted
  event IDs по всем old/new variant prefixes из независимо verified
  source incidence shadow. Новое событие в direct/reverse одном route
  может сделать прежнее, само не редактированное событие ambiguous.
  Оба сценария и их revoke проверены fresh-full parity.
- Local chain closure: проход от changed qualified prefix до его
  downstream consumers на 1–2 hops в **старом и новом** dependency graph,
  plus непосредственно changed target. Это выявляет добавление/отзыв
  temporal ambiguous predecessor, moves context/identity/time и
  исчезновение/восстановление цепочки. Fit/Cal entity/group partition
  counts и no-duplicate cell проверяются до publication. Недостаточно
  подтверждённая или несовместимая history не превращается в sample.
- Для каждого valid feature отдельный immutable **dual semantic/
  provenance Merkle tree**, key — declared categorical cell. Semantic
  leaf pinned partition+cell+exact alpha sufficient statistic.
  Provenance leaf pinned semantic+digest всех exact actual chain receipts.
  Только affected leaves изменяются path-copy. Feature version
  монотонно растёт при любом изменении root, даже если следующий source
  change вернёт старый mathematical root (ABA). Полный source receipt
  proof и fresh full collect вычисляются как независимая diagnostic
  контрольная линия, не при каждом normal tape commit.

### Capability law: data compatibility vs source provenance

TapeLaw (law.py) admission связывает exact tape identity, owner token,
feature, semantic/provenance root, monotonic feature version, immutable
Spec object, cal gate и content digest. Global source epoch больше не
убивает все модели, но tape.current требует exact actual current Atlas
State/Delta и source guard. Изменение source authority вне managed gate
делает tape и все capability stale.

1. Unrelated qualified event, который не участвует ни в одном sample:
   feature roots/versions неизменны, **exact старый Law object остаётся
   действительным**, без рекапсуляции.
2. New chain только для feature8: feature17 exact old Law остаётся
   действительным; feature8 требует refit.
3. Source revision изменил Pin всех полей цепочки, но достаточную
   статистику alpha только feature8: feature17 **не** может вернуть
   старый receipt capability, provenance root изменился. Explicit rebind
   проверяет exact unchanged semantic root, split counts/support и
   текущий source proof, использует **тот же immutable Spec object** с
   новым допуском/версией; не refit и не использование held target.
4. Actual semantic sample change требует нового fit/cal. При revoke
   дополнительного train chain mathematical roots могут вернуться
   к исходным, но old affected capability не воскресает автоматически.
   Explicit rebind к новой feature version допустим, если current exact
   semantic dataset действительно та же и provenance заново закреплена.
5. Exact acquired target field прочитан из actual HKB memory и receipts,
   правит наблюдаемую линию; none/inadequate/conflicting/revoked target
   с history tombstone не получает право на fallback law. Hypothesis
   содержит только actual prefix source receipts, feature law proof,
   не observed ordinal/target identity/action permit.

Граница доверия: actual immutable Atlas path proof + precise owner
Guard, in-process trusted code и private tape routing maps, exposed
read-only. Нет защиты от arbitrary Python reflection/base-class writes/
подмены самого trusted source code. Calibration-specific transaction
может отказаться от source batch при violation fit/cal contract; обычные
HKB facts вне этой экспериментальной tape не запрещаются. Полный strict
bootstrap source-completeness не отключён. No target leakage: held-prefix
и held-truth отдельные owners, только actual fit/cal source chains в tape.

## Regression suite

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -m unittest \
experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.test_tape`

**13/13**: exact cold sample proofs, actual row/Pin references, local
revocation, partial stale CAS exact Atlas+tape roots/token rollback,
duplicate fit/cal cell, group leak, ambiguous temporal predecessor and
revoke, same-forward-route target competitor and same-reverse-route
prefix competitor with unchanged event IDs, context move/restore,
exact replay roots/version stable, hidden equal-content actual Atlas
bucket replacement rejected, forged law version/content certificate
rejected, unrelated actual source acquisition retains exact old Law
capability + valid HKB hypothesis.

## Independent incremental panels

bench.py uses fresh 273201/273203 worlds same schema as Wave9, no
held data passed to train. Initial 128 fit +128 cal =256 qualified
chains (1536 true source receipts), then +352 fit chains =608
qualified chains (3648 true source receipts), each actual chain
6 independent receipts. 36 actual batches/world (≤60 receipts/batch,
last12). Actual source CAS and local tape time measured separately.

Independent collect after every stage recomputes all qualified events,
chains, alpha arrays, partitions and global source receipt proof from
current owner. Exact numpy array equality, count and proof. Selected
checkpoints additionally cold Tape(owner) full strict immutable
Atlas bootstrap + dependency maps + dual Merkle roots, including
actual Stamp row/Pin identities. No hidden target source lookup.
Full collect diagnostic outside measured source/tape phase.

**72 append batches +18 local batches =90 genuine committed batches,
4450 actual authenticated source receipt mutations across two worlds.**
Each append/local batch independently full-collect exact arrays and
global receipt digest. Initial/final and rejected leak rollback also
full-collect; total 96 full source sample comparisons. 30 cold full
Tape rebuild checkpoints including all local operations and both
initial/final/leak checks, exact dual roots/event stamps/dependency maps.
No rank/model outcomes used for sample admission.

| Append 256→608, 36 batches/world | 273201 | 273203 |
|---|---:|---:|
| Actual new source receipts | 2112 | 2112 |
| Authenticated source phase, ms | 3604 | 3603 |
| Incremental tape stage + publish, ms | **466** | **702** |
| Inclusive actual transaction, ms | 4092 | 4325 |
| Independent full collect after every batch, ms | 27 191 | 27 044 |
| Full collect / local tape phase | 58.3× | 38.5× |
| Estimated same source phase + full collect, ms | 30 795 | 30 647 |

Aggregate local sample maintenance 1.168s vs independent full collect
54.235s (46.4×). Inclusive actual source+tape 8.417s vs estimated
same authenticated source phase + full collect 61.442s (~7.3×).
The latter is an additive comparison of separately measured source
and diagnostic phases, not a second end-to-end implementation timing.
Shared local compute and concurrent final cohort processes;
descriptive wall numbers, no universal speedup claim. First sequential
pre-coposting broad cohort also had 569ms tape vs28.527s collect;
final numbers above are fully corrected dependency audit.

Cold full Tape rebuild with actual source bootstrap at 266 /436 /608
chains (ms): 668 /1182 /1973 in first world;693 /1188 /1667 in second.
Normal batch 10 new chains touches 30 direct events, median tape
9.93/10.06ms; max dual path nodes282/279. At final local writes
source-compatible orphan tape0.364/.359ms, feature-only chain1.224/
2.545ms, correction0.752/.720ms; complete full collects~0.92–1.28s.
Wide revoke exactly24 dependent targets: tape1.48/1.57ms vs full
1008/1023ms, inclusive source+tape40.3/41.8ms. Wide reacquire24:
tape13.43/16.29ms vs full927/1229ms, inclusive88.0/115.4ms.
No unmeasured Atlas speed claim: source phase actual common Wave8 audit
and precise receipt CAS remains explicit.

Local lifecycle per world (each verified full collect and cold roots):

| Actual source action | Semantic feature change | Provenance feature change | Model consequence |
|---|---|---|---|
| Unrelated observed target, no chain | none | none | exact old TT + rule object current |
| New feature8-only qualified chain | 8 | 8 | refit TT only, exact old rule retained |
| Revoke extra source support | 8 (old root restored) | 8 | old version stale; explicit same Spec rebind, rule unchanged |
| Feature8 correction on existing receipt cohort | 8 | 8,17,27 | TT refit required; rule rebind exact Spec, no fit |
| Restore actual corrected Source at next revision | 8 | 8,17,27 | old TT/rule Spec re-admitted to current proof |
| Ambiguous temporal prefix competitor | 8,17,27 | 8,17,27 | affected chain excluded |
| Revoke competitor | 8,17,27 | 8,17,27 | original samples roots restored, explicit rebind |
| Wide revoke 24 target chains / 48 receipts | 8,17,27 | 8,17,27 | only these dependent samples removed, affected laws stale |
| Wide reacquire 24 chains, true next revision /48 receipts | 8,17,27 | 8,17,27 | semantic roots restored; new provenance, same Spec rebind |

Exact invalid duplicate Fit/Cal cell batch rolls back all actual
source and fast tape state, not "ignore" leaked target. Source
history stays source authority. Known temporal prefix competitor
changes distinct predicate (additional same-route negative controls
in tests).

Held request evaluation: actual 512D prefix recovery with exact factual
parity and separate frozen truth owner, same law/family gate as Wave9.
Local acquired target exception lifecycle: single source refuses,
two independent sources exact fact (including arbitrary feature),
disputed revision refuses, corroborated revision exact corrected
fact, revoke one/both refuses even current deep law; nearby unrelated
hypothesis unchanged. Unknown chronology/context/role/prefix refuses.
No native answer, no inferred source action.

Both fresh worlds choose TT rank2 (feature8) and pairwise rule
feature17. **384/384** selected held TT hypotheses near-exact
(max triangle error4.38e-8), **384/384** exact-near learned rule
(max4.01e-10), **768/768** random/unstructured/arbitrary law refusals.
Neither hypothesis includes a target source Pin or action permit.
Full actual selected request evaluation ~11.86/11.75s per world
(geometry/source read and source qualification dominate optional model).
Hypotheses exact source receipt proof on prefix and per-feature law
admission; exact target exceptions are source facts, not model
inference. Two unrelated held predictions exact protected after
exception lifecycle; 22 acquired/revised/revoked/unknown cases across
two worlds, all fail closed where unqualified. Held target exception
mutations occur in distinct prefix authority, never feed calibration
sample tape.

## Cost and design decision

Memory accounting deduplicates unique reachable Python object
identity, owner actual persistent Atlas/History/Pin/raw, guard, compact
source incidence and tape separately. Tape extra includes actual
event row/Pin refs + derived scalar chain samples, prefix/need indexes,
split counts, cell map, dual-root nodes, no duplicated numerical facts.
Materialized logical tape metadata references existing ordinal source
receipts and events, stores 8-byte alpha per valid feature + SHA proof,
dual node digests/topology; no implemented wire restore. Can reconstruct
from actual source receipts on cold start (expensive by design).
No claim of RSS/allocator footprint, no hidden model/target cache.

| Phase / bytes | 273201 | 273203 |
|---|---:|---:|
| Initial owner authority heap | 18 949 649 | 18 947 297 |
| Initial tape additional heap | 1 639 541 | 1 618 121 |
| Full persistent source owner heap | 43 726 287 | 43 716 075 |
| Full precise guard + source independent incidence | 160 438 | 160 438 |
| **Full tape additional heap** | **3 387 541** | **3 369 271** |
| **Total full owner+guard+incidence+tape** | **47 274 266** | **47 245 784** |
| Initial logical materialized tape wire | 383 669 | 377 189 |
| Full logical materialized tape wire | 765 290 | 759 460 |
| Full dual-root nodes | 6114 | 6027 |

Full tape additional about7.7% on actual persistent source owner.
Wave8 owner is itself larger than original stock Atlas (not hidden
new whole-HKB compression); no raw duplication. Full tape logical
wire components first world: event references142272 B, dependency
index128930, partition counts42566, chain derived samples+proof43168,
dual tree nodes/refs404706, cell map3648. Actual source raw history
3.70MB shared, not stored again in tape. Logical checkpoint can
reconstruct tape from source history instead of materializing
additional ~0.76MB, at cold rebuild cost.

Admitted feature8 TT Law heap2086B, logical wire1053/1054B;
feature17 exact learned rule Law heap2251B, wire1407/1405B.
Both retained model cap4096B incl per-feature proof/version/admission.
Rebind preserves exact Spec factor object but publishes new proof/
version only when source-compatible sufficient-statistic root matches;
unrelated capability remains exact object without rebind.


Cold full rebuild remains verification escape hatch. Feature training
arrays are currently traversed from affected feature tree and models
refit conservatively when semantic root changes; there is no incremental
TT parameter update proof yet. Exact semantic-equivalent rebind does
not train at all (counts/support/current proof checked). Model
per-law cap 4096B incl admission/proof; source tape is separately
metered fast memory, not free metadata.

Do not make default runtime. Candidate for fast source-qualified
consolidation feeding detached deep law; native causal validation still
separate. Next optimization: shared receipt-only provenance tree for
features with identical chain coverage (current dual digests include
feature semantic hash), compact node arrays and conditional warm
low-rank local correction when semantic sample changes. Preserve
feature monotonic version, exact old receipt identity, fit/cal partition
and independent full compare.

Raw results_final.jsonl and verify_results.py; reproduce
python -m experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.bench
with OPENBLAS_NUM_THREADS=1, PYTHONDONTWRITEBYTECODE=1.
