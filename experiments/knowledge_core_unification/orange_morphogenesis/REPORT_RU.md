# Orange M01–M03 — локальная морфогенеза и коррелированные траектории

**База:** multidimensional Wave14 `a56e3ca0a1846c2df9abd8711d2f4f2b23ca5679`.
Синхронизация Orange `cc33c0273456e3014e0183cdc871ee5fd452356a` имеет два родителя:
старый Orange 5cd5d836 и Wave14. Всё дерево Wave14 сохранено побайтно;
добавлены 1027 Orange-only путей, 28 пересечений получили reviewed upstream
вариант; исторический Orange не удалён. Изменения ниже только в Orange.
Реальные компоненты HKB/Atlas/VASA используются в detached тестах, но без
нативных спайков или физической пластичности.

## M01: Source-qualified local update of distributed M

Wave14 использует superposition страниц: (M_p=\sum_s B_s v_s), где
(B_s) — знаковое адресное связывание на Walsh-базисе. Обновление источника
не обязано перестраивать все страницы. Определяем старое и новое множество
зависимостей события, включая варианты в другом контексте/роли. Страница,
не пересекающая изменившиеся адреса, остаётся тем же immutable объектом.
Затронутые страницы заново получают **только текущие квалифицированные**
Atlas-поля. Конфликт/отзыв может удалить координаты; новые записи добавляются;
при фрагментации сверх бюджета действует полная компактификация.
Выход — настоящий HKB `Memory`, совместимый с существующим frozen
`Program`/unified A/B reader. Инференс не получает права записи.

Два режима:
- `Snapshot.capture/refresh`: произвольные уже завершённые source-изменения;
  дополнительный сжатый индекс содержит только fingerprint источников и
  адресные зависимости, не значения. Проверяет старый digest M и digest
  индекса, повторно читает связанные события. Не подпись и не внешняя
  аутентификация.
- `owner_update.write/revoke`: предпочтительный single-writer вариант в
  контуре, где M-владелец выполняет ровно одну операцию через существующий
  KnowledgeBody. Извлекает старые и новые зависимости непосредственно у
  Atlas, не доверяет внешним dirty hints, принимает exact replay только
  с предусмотренным Atlas CAS. Stale M не может инициировать запись.
  **0 дополнительных постоянных байт dependency index.** Если внешний
  источник обновился, сначала reacquire/режим Snapshot. Если source commit
  завершился, но M публикация не удалась, старый M остаётся stale; это не
  rollback уже зарегистрированных свидетельств.

| CPU panel | Independent panels | Changes | Full-address comparisons | Maximum value error | Median paired speedup | Median factual reads saved |
|---|---:|---:|---:|---:|---:|---:|
| Packed Snapshot vs hardened stock refresh | 18 | 90 | 9570 | 1.10e-14 | 1.88x | 93.28% |
| Owner update vs stock source write+refresh | 18 | 108 | 11470 | 1.24e-14 | 4.17x | 93.94% |

Seeds and widths 256/512, 32/96/192 synthetic held entities, exact canonical
Atlas journal parity for paired owner panels. All recovered addresses,
masks and values agree within 1e-10; owner tests include cross-context
event conflict, moved event, exact replay, rejection of stale source CAS,
revocation, insertion, and actual compaction at tighter budget. Owner
paired medians for 32/96/192 entities: 3.49x/4.17x/5.05x. Worst timing ratios
0.94x (Snapshot), 0.97x (owner); wall time is noisy, not a guaranteed speedup.
Packed index median 45.4% of stock M payload+directory; local M plus index
median 1.36–1.53x across sizes. Intermediate unpacked index (archived JSON)
was 168.6% of stock M; compressed bytes substantially improve overhead.
Owner memory bytes median 1.0x, range 1.00–1.32x (local fragmented pages).
These figures exclude existing Atlas storage, Python allocation/RSS and
energy; all timings include the relevant local read/refresh logic, owner
timings include the actual source mutation. The packed Snapshot index is
transiently decoded, not an O(1) algorithm. No measured native speedup.

Integrated A/B proof: two independent seeds, fixed 64D VASA view, packet,
Catalog and Θ; correction produces conflict then the newly witnessed
inferred composition, stale prior is denied. Other protected trajectory
is exactly unchanged (excluding M generation ID). Unseen OOD cue does
not authorize inference; result cannot be reinserted as source observation.

## M02: Integrity — demonstrable stale-generation and operator defects

Original Wave14 `Memory.refresh` could reuse bytes of a corrupted stale
page and calculate a **new valid digest** after an unrelated legitimate source
revision. Reproducer: zero out held-0 page, revise held-24 with two groups,
call old refresh; content_current=True but held-0 recover=interference.
Hardened refresh checks old digest before any reuse or no-op; only initial
empty acquisition sentinel may lack digest. Tests reject corrupted page and
dependency manifest, while normal update still works.

Also pin actual frozen Law payload. Previously `Program.current` checked
only source epoch, not whether the immutable law tuple still matched the
recorded digest. `Program.content_current`, travel and unified read now
fail closed on modified law bytes. Exact source authority is unchanged.
These are local integrity checks, not signatures or protection from a
malicious owner able to construct new self-consistent digests.

## M03: correlated multi-hypothesis trajectory without a D² tensor

Wave14 `unified_read` deliberately withholds trajectories for HKB correlated
alternatives. A/B extension `correlated_trajectory` takes the real candidate
route and factual joint read, then evolves each complete alternative under
the same frozen HKB relation laws. Do not mix before a relational operation.
For branch vectors (z_k) and masses (w_k), store rank ≤2 representation
rather than dense second moment (\sum_k w_k z_k\otimes z_k). When needed,
contract on two known facet bases (B_i,B_j):
(J_{ij}=\sum_k w_k(B_i^T z_k)(B_j^T z_k)^T).
The full branch state remains available to a prospective reader. Two
positive-mass soft dependent facets with unknown dependence yield no joint
tensor. Product for explicitly independent full-strength supplied facets is
a **model assumption**, never evidence of true joint prior; no extension of
independence to unmentioned axes. If any branch fails, return uncertainty,
not silent renormalization. Factual lane is identical and execution denied.

**24 matched panels** (3 seeds × 2 widths × 4 held ordered paths):
correlated (P,P)/(Q,Q) and anticorrelated (P,Q)/(Q,P) alternatives have
identical inferred marginals but joint L1 distance 2, matching an independent
generator's oracle in all 48 pair outputs (atol 1e-10). Stock unified trajectory
rightly refuses all 24 corresponding alternative packets. This is not a
claim that orthogonal linear laws learned nonlinear correlations; the
representation preserves input correlation for later consumers. Low-rank
geometry = 2 × D × 8 bytes plus branch metadata instead of D²×8, but a sparse
explicit branch table can be smaller and equivalent; no HDC memory/speed
superiority over that strong baseline established. Branch hex in wire and
navigation metadata add cost beyond logical geometry.

Mathematical background: Smolensky, [Tensor product variable binding](https://doi.org/10.1016/0004-3702(90)90007-M);
Kleyko et al., [HDC/VSA Part I](https://arxiv.org/abs/2111.06077).
They motivate distributed structured binding, not the measured Lane-specific results.

## Reproduce

From repository root, NumPy with single CPU BLAS thread:

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s experiments/knowledge_core_unification/hkb -p 'test_*.py' -q
python -m unittest discover -s experiments/knowledge_core_unification/hmce/vsa2_projector -p 'test_*.py' -q
python -m unittest discover -s experiments/knowledge_core_unification/orange_morphogenesis -t . -p 'test_*.py' -q
python -m unittest experiments.knowledge_core_unification.global_merge.test_unified_read -q
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_local_refresh
python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_owner_update
```

86 HKB +72 VSA projector +10 new Orange test methods +1 unified = 169 tests
passed (new tests contain many independent subpanels). Raw benchmark JSONs
included. Native Stage5/6 remains gated. Next: source-qualified unified
experience writing (one observation→joint A/B update; no duplicate Atlas
authority), low-rank alternative read under recurrent evidence, then
frozen-native bridge only after shared held composition and retention.
