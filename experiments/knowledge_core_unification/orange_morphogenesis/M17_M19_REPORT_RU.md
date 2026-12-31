# M17–M19 — specificity falsification, timing/count tradeoff, ATP dose

База 1759467 (Orange M16 + общие Wave15B/C eb51130). Wave15C настоящего
малого Flat на независимом повторе gain0.75: Mesh bound9/12 и sham9/12.
M14/M15 установили изолированное причинное влияние M на spikes/Mesh,
не его смысловую специфичность. Далее проверяем именно specificity,
не выбираем удачные seed или amplitude задним числом.

## M17: строгий equal-information matched sham

Два source world 2046/256 и 2048/512, actual current source-qualified
A/B memory trajectories при новых наблюдаемых 64D cues. Независимые
cue groups: 6 fit, 2 calibration, 8 held на panel; variance от source
view, matched query and M. Два predeclared receiver seeds, два gains
0.35/0.75, amplitude12. **Sham** фиксированная независимая cyclic
per-facet permutation всех трёх pole coordinates в 192D Walsh pole
subspace. Сохраняет active facet mask, все simplex weights, нормы,
угол относительно исходного cue и межсостояний; не подменяет evidence.
Одинаковая projected drive norm, same physical receiver root and
weights checked; mesh принимает только spikes. Cue-only control.
Offline nearest centroid trained on independent fit groups, strict
zero-error calibration selects threshold; held never used to fit.
Это диагностика различимости двух состояний, не native decoder.

8 matched panels (2 source worlds ×2 receivers ×2 gains), 128 held
state decisions per arm; 24576 actual isolated tick cycles.
Числа **correct / wrong / refused**:

| Mode | Bound timing | Sham timing | Bound mesh | Sham mesh |
|---|---:|---:|---:|---:|
| Stock gain .35 | 33/1/30 | 31/1/32 | 23/1/40 | 31/2/31 |
| Stock gain .75 | 41/0/23 | 50/0/14 | 40/0/24 | 42/0/22 |
| Stock aggregate | 74/1/53 | 81/1/46 | 63/1/64 | 73/2/53 |

Spike-count diagnostic 0/128 with 128 refusals for both, stock
phase/timing matters. Cue-only 128 refusals in every diagnostic.
Bound **не показывает устойчивого преимущества**, как и более сильный
полный Flat Wave15C. Causal response != semantically useful coding.

## M18: centered basal mode on EXACT SAME held cues

Existing optional centered dendritic mode is compared on the same
source worlds, receiver seeds, gain and cue partitions. Not independent
replication; count distribution is less saturated. 24576 additional
tick cycles, 128 decisions per arm.

| Representation | Bound correct/wrong/refused | Sham correct/wrong/refused |
|---|---:|---:|
| Temporal spike trace | 37/7/84 | 55/6/67 |
| Population spike counts | 70/5/53 | 75/8/45 |
| MESH trace | 48/2/78 | 54/5/69 |

Cue-only all 128 refused. Counts now contain discriminative information
unlike stock, but sham also benefits. Tradeoff: count coverage vs wrong
admissions and timing. Neither stock nor centered gains qualified for
native semantic decoding. No native default change.

## M19: state-dependent dose diagnostic (simulated ATP, not measured energy)

Actual biological component simulation state rather than invented
external energy: identical cue-only preconditioning 0 or 128 real
native cycles followed by 64 memory-read cycles, matched root pins and
weights per arm. 2 volumes ×2 receivers ×2 centered modes ×2 preconditions
=16 panels per curve, 7 arms, 14336 physical cycles per curve.
Fixed gain .75 vs adaptive gain from actual memory-zone USNeuronPool
mean ATP before each step, linear clipped policy:
g(E)=.75*clip((E-low)/(high-low),0,1).
Drive norm stays fixed; only relative M influence changes. Mesh receives
actual spikes exclusively. No metabolic array assigned by hand, no
plasticity, no target IDs, no hardware energy or semantic read claims.

**Predeclared first curve low.85/high.98:** observed pre-read ATP
0.98077..1.0; policy never engaged in 32 A/B arms. Identical total
3763 read spikes and ATP, 13/16 A/B mesh differences in each.
Three conditioned panels fail even to produce A/B mesh distinction.
Valid negative result: the threshold does not match these dynamics.

**Exploratory second curve low.97/high1.0** chosen AFTER measuring those
physiological states, not by inspecting correctness labels. On same
panels adaptive gain mean .437 (stock .339, centered .535), all 32 bound
arms dose lower at some ticks. Fixed 3763→adaptive 3707 spikes (−1.49%);
mean final simulated ATP +0.000107 (14 improved,13 unchanged,5 worse).
Centered 1712→1657 spikes, stock 2051→2050. A/B distinct mesh in 13/16
for fixed/adaptive/sham. No robust semantic benefit established; the
stateful coupling can be measured, but this exploratory policy is NOT
qualified or proposed for default activation. A future independent
qualification must jointly beat equal-info sham, preserve known/unknown
factual integrity and constrain actual resource costs. Real device
energy measurement not performed.

Reproduce from repository root with installed pinned Torch CPU:
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_native_matched_sham --out stock.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_native_matched_sham --centered --out centered.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_metabolic_dose --out dose.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_metabolic_dose --energy-min .97 --energy-max 1.0 --out responsive.json

All research-only. HKB final 103/103; Orange final 21/21; Wave15B 38/38;
Wave15C 6/6; earlier Wave15A 39/39. No main modifications.
