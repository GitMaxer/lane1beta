# Track C3 — independently learned local sensory charts and stable cross-context identity

## Hypothesis and experiment

Stable observed UIDs remain identical across contextual sensor worlds. Each context gets an independent noisy 16D sensory observation geometry and its own observed cue/start/end transitions. Same cue may produce different observed UID outcomes because local coordinates differ. Context markers are actual raw phrases grounded during training; the inference planner receives only raw words, not context or role IDs, targets, latent coordinates or the synthetic world oracle. Context switching keeps UID and resolves in destination chart; it never reuses a local numeric coordinate address as a global identity. A current-context missing UID or relation with no observed support explicitly abstains.

Five contexts: two independent full 4×4 products, one fully grounded sensory-only context with **no** relation training, one 3×4 partial inventory, one deliberately random non-product sensor geometry. Two full products are arbitrarily related by same-UID permutations and independently rotated sensory bases; pooled global C2 chart learns from both (more repeats) but cannot assume one common geometry. Local charts inferred by C2b exact product-neighbor certificate and independent repeat halves, no supplied coordinate or size labels. One cue deliberately contradictory only in one context; same cue independently coherent in the other. Baselines: same context-scoped observed data with dense local sensory ridge and nearest observed identity snap; exact local graph/memo chaining; one global pooled C2 chart with same context-scoped relations. Context inventory and raw context alias grounding provided by observed synthetic training, not autonomously inferred natural-language context discovery.

## Explicit correction and provenance

Initial actual exploratory seeds149/151/157 exposed a real fixture/parser collision: `nova` is both one observed lexical context marker word and one stable entity alias. The old parser reinterpreted words *inside a complete learned multi-token context phrase* as extra mentions, and an isolated resolved entity alias as a missing context marker. Initial raw/code preserved in `initial-lexical-collision/`, no silent correction of results. Minimal separate parser fix identifies complete learned phrase spans first, rejects overlapping/incomplete/unknown cues, masks only those actual positions in mention resolution and admits a standalone genuinely resolved alias as identity. No true labels, hard-coded word, chart/gain thresholds, training data or scientific panel changed. Corrected exploratory proof retained. Fresh fixed seeds163/167/173 next run, all noise levels unchanged and fixed.

## Actual fresh validation (σ=.12, three seeds)

All four local product geometry contexts infer exact chart (each complete posthoc oracle pair geometry); global pooled and nonproduct random context all refuse. Strong dense local baseline ties on in-class successes; context scoping and correct stable identity transport matter.

| Fixed test | Local learned chart | Local dense ridge | Exact graph | Pooled global C2 chart |
|---|---:|---:|---:|---:|
| Unseen full-context defined relations |186/186|186/186|0/186|0/186|
| Same panel actual closed-domain |24/24|24/24|0/24|0/24|
| Unseen partial-context defined/closed |36/36 +24/24|36/36+24/24|0/36+0/24|0/36+0/24|
| Three-step cross-context chains |96/96|96/96|15/96|0/96|
| Same cue, different context answer: both exact |46/46|46/46|14/46|0/46|
| Switch into partial inventory: defined |36/36|36/36|7/36|0/36|
| Switch into partial inventory: missing UID, exact known prefix |12/12|12/12|8/12|0/12|
| Sensor-grounded heldout context, relation never observed |48/48 explicit abstain|48/48|48/48|48/48|
| Contradictory cue in one context |12/12 refuse|12/12|12/12|unqualified chart|
| Same cue coherent other context |12/12|12/12|9/12|0/12|
| Uncertainty chain, preserve real known prefix |12/12|12/12|partial exact graph support|0/12|
| Known defined relation on random nonproduct geometry |63/63 abstain|63/63 wrong|63/63 abstain|63/63 abstain|

**Selective coverage vs error:** at σ=.12 the local chart has full defined coverage with zero wrong answers on in-class contexts. For non-product defined cases coverage0 (safe refusal, not correct knowledge), local dense has coverage1 and all63 wrong. At σ=.30 local chart rejects all contexts in these seeds while dense94/96 cross-context chains correct, two wrong. At σ=.60 dense27/96 correct and69 wrong vs local all unavailable. This is a conservative structural inductive bias, not broad superiority or robust arbitrary noisy geometry. heldout sensor-only context shows chart discovery cannot infer new cue meaning without observed transition evidence. Exact graph provides known edge fallback candidate for later research, not currently used by chart model.

## Cost and reproducibility

```
cd multidimensional-knowledge-20261229/relations/wave3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_context_relations.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python run_wave3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python run_fresh_validation.py
```
12/12 tests PASS; includes lexical homonym context/alias, malformed/ambiguous/unknown context, same cue different context, stable identity cross-chain, absent identity, exact scoped conflict, partial chart and non-product. Fresh CLI repeat scientific results identical with only explicit independent build/evaluation wall timing excluded from repeat check; complete original raw timing preserved. Actual 0.710s, peak31420 KiB; one thread env. Fresh σ=.12 mean build/eval seconds: local chart .0123/.00822, dense .00216/.00877, global chart .00242/.00713, graph .000426/.00575. Not native performance/efficiency claim.

Frozen source hashes: context_relations.py 049ac95244831bb48c9af100abe1a77bcd1e81de4655549bb5380b7c4fd3595c; run_wave3.py bd49485bc3484af0f411fe5a9a78ae91ef2139f2400abf291cbd2ef50302b07b; run_fresh_validation.py c2a51c1dbf59f6f09835836131eabefd2880070a83b2dafdca17f4d9789e5232; tests a4e5efd72cd834dccc05976a164be8f665915180711fc7a701e92d8351da2a1f. Initial lexical collision raw3b4d2687489fda0023231bc1b15b44dea52ee6ab34939744804d65b7efcd0df9; corrected exploratory9336b2ae16702541012d7364bbcd082d27e231dd782f407193cccb323000a2e8; fresh477d765e40d53ff4cd5f469c4aa9e8782265626c11bb0d38695c82f3c0e5e062; independent scientific repeat5801aac8d254590b056c5dc239e8e6c394341422e5df90e24cc84268a7e87027. No native owner, checkpoint, code defaults or remote writes.
