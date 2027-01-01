# NKB-3 — Unified Geometric Cognition & Native Plasticity

База shared: aa05ed1a466d3bafdaa805b7366ef921a59d864a. Blue reference: 4249c53230af3f932771e55227c2cc49b40412db. HKB Ultimate разрабатывается независимо; ни вторую память, ни decoder, ни специализацию Blue/ASAP здесь не создаём. Main не изменяется. Все механизмы opt-in.

## Unified geometry interface

`GeometricKnowledgePort`: authority-owned validate/plan/interaction/open. `NKB2GeometryPort` использует существующий bank + CoordinateView; ни копии фактов, ни подмены source tags. HKB Ultimate затем может реализовать единый контракт. `adapt` выбирает минимальный бюджет по typed demand, начиная с реально допустимой authoritative ZAP ranking (at most two calls), не изменяет h, не форсирует dormant. Это явная внешняя типизированная потребность, не доказанное автономное обучение классификатора. Реальный Window заново вычисляет физиологию и явно подтверждает/откладывает роли.

Sparse interactions: только пары реально активных ролей через прежний CountSketch/FFT; не полное внешнее произведение. `evidence` сохраняет отдельно signed role/pair alignment, deferred, operator calls; не усредняет конфликтующие контексты и не утверждает factual truth из cosine. `ContextMiniMap` строится на существующем FIT-only LocalOrientation; обратная проекция canonical object через ортонормальную локальную базу + временный ортогональный residual, relation/context intact; проверяет exact canonical fingerprint, stale/context/lease guards. Derived residual не является другой HKB, не заявляем компрессию. Обучаемая направленная навигация использует существующий signed GOA, не nearest-vector lookup. Новая геометрия пока проверяется contract tests; не выдавать синтетические Event за physical acquisition.

Blue bridge: `blue_readout` передаёт **реальные** Blue RoleAdmission/PrefixReceipt их собственной реализации observe; не строит вымышленную ленту из hash. Не активировать ASAP без native utility. Референсный контракт Blue извлечён из указанного immutable commit отдельно, кода Blue в NKB-3 не копируем. Геометрический интерфейс и адаптивный readout остаются независимыми.

## Causal native teacher acquisition

Два seed 28461/28463, exact tokenizer, 50 257 vocabulary, CPU one thread, sequential. Начальная factual HKB — две действительные страницы через stock observe, actual native lesson and event-qualified Session.learn_observed; без Y575 lexical chart или fitted legacy witness. Начальные обучающие ответы являются отличными однотокенными навыками; новый shared prefix никогда не обучался при acquisition. Новый source association задан заранее точной ссылкой north/south marker на соответствующую фактическую страницу (не автоматическое разрешение литерала). Новое supervised обучение — две реальных native lesson, shared-first distinct-second; никаких внешних projector updates/readout target injection. Одинаковое physical parent (runtime/RNG/clock, HKB, W) восстанавливается перед каждой рукой.

1. **genuine** — точные приобретённые ролевые поля в post-CA3 window.
2. **observe** — та же plan и физический native teacher без ролевой инъекции.
3. **geometry_sham** — fixed orthogonal within-role permutation, norms and per-role Gram retained, same inventory and weights; record explicitly sham:..., never authoritative page. At each matched slot sham is capped downward to previously observed genuine requested dose (never boosted above current native cap); actual norm of y−x measured in both. Missing genuine slots zeroed. If strict match fails, causal comparison qualified only on matching slots, no same-dose superiority claim.

Budget=2 fixed for all training arms, adaptive preflight separately on actual parent chemistry, without ticks. Measure actual teach tick, spiking_token_updates, represented tensor delta counts and L2 per w_ff/w_fb/w_rec, dendrite, SLL W. Native new acquisition means actual learned new free response, not weight changes alone. HKB remains immutable; no new durable owner. Before/after free generation stock and typed on same state, full-vocabulary argmax and actual natural EOS; old prompt retention separate (no claim unseen-word generalization). Explicit no successful legacy witness route. Paired source/hkb route is an explicit known factual source, not autonomously inferred answer. Failed/absent learning remains in denominator.

## Cold receiver

Previous proof: private local 28463 qualified runtime checkpoint, full runtime + RNG/clock/projector/source proofs, no live chart serialized. Restore exact hashes, reconstruct original chart from observed source packets, verify exact chart map hash, then **live 4/4 held Y575 positive gate**. Remove only carrier mixing, preserve ordinary CA3/native guard and W. Reuse RACR panel (fit role-specific swaps then held observe, CB, correct, swap, flat, Gram; phase arm only if genuine nontrivial schedule). Distinguish source-only receiver (no duplicate HKB) from acquired-page training. No 4/4 at preserved chart counted as HKB autonomous success.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.knowledge_core_unification.nkb2_role_resonance.verify_inputs --assets ASSETS
python -m pytest -q tests/test_native_knowledge_core.py tests/test_native_knowledge_coordinates.py tests/test_native_role_resonance.py tests/test_native_geometric_cognition.py
python -m experiments.knowledge_core_unification.nkb3_unified.causal_native --assets ASSETS --seed 28461 --out PRIVATE/28461-causal.json
# same for 28463; not concurrently with another heavy process
python -m experiments.knowledge_core_unification.nkb2_role_resonance.receiver --assets ASSETS --seed 28463 --directory PRIVATE --checkpoint PRIVATE_CHECKPOINT --prior PRIVATE_PRIOR_REPORT
```

All raw physical logs, generation traces, W and runtime stay private; only code/protocol/test/aggregate results published. No default-path or prior pinned source modification.

### Additional causal control on qualified cold owner

`cold_plasticity.py`: same private 28463 runtime, exact source proofs and chart, full positive 4/4 qualification repeated. Then distinct training study: genuine **source-only** typed packets from sole Y575 memory, observe and same-dose Gram role sham on identical restored C owner. No native NKB1 page duplication (bank empty throughout). Two fixed FIT0 lessons, no chart/legacy route in teaching (stock query mode). Free stock/typed after learning with only chart mixing disabled while native literal guard preserved; fixed HELD test0 per each source (2 cases, not selected by outcomes). Separate chart-on retention of those two cases, not an autonomous knowledge result. Match actual doses using measured delta, no cap boost. This additional study addresses possible null ceiling in the fresh acquired-page cohort, but does not claim that source-only packets constitute acquired NKB1 pages. Private checkpoint never published.

```bash
python -m experiments.knowledge_core_unification.nkb3_unified.verify_inputs --assets ASSETS
python -m experiments.knowledge_core_unification.nkb3_unified.cold_plasticity --assets ASSETS --checkpoint PRIVATE_CHECKPOINT --prior PRIVATE_PRIOR_REPORT --out PRIVATE/28463-cold-plasticity.json
python -m experiments.knowledge_core_unification.nkb3_unified.aggregate PRIVATE experiments/knowledge_core_unification/nkb3_unified/aggregate.json
```
