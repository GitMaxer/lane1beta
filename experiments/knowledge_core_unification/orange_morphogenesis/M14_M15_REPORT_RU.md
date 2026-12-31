# M14–M15 — причинный физический read M-only через настоящие D1–D7/spikes/MESH

База Orange 812531f (M12/M13, shared Wave15A). Это изолированный
native component experiment, НЕ активация в Flat, не новая native rule,
не natural-language generation, не чтение ответа из Mesh напрямую.

## Физический стык без decoder/logit injection

native_m_read.latent использует только **текущий qualified HKB read**
и реально восстановленное из distributed M состояние Field. Проверяет
M generation, frozen Program owner/epoch/digest, совпадение исходной
trajectory wire. Применяет те же обученные frozen relation laws к
восстановленному состоянию в Walsh basis 256/512D, проверяет независимый
decoded output. Полученный latent z — результат гиперпространственного
взаимодействия, не target identity и не добавленный ответ. Никаких
фактических значений не подставляет при отказе. Flat witnessed field
используется только отдельным равной информации экспериментальным
контролем, не runtime fallback.

64D fixed measured cue помещается в комплементарное подпространство
того же 256/512D basis, orthogonal to the HKB pole axes. Dendritic
interaction input — нормализованная сумма cue и normalized z.
Одинаковая норма drive в matched arms (proxy, НЕ измерение энергии).
Два native DendriticTree с реальными 7 ветвями, actual USNeuronPool,
реальный CorticalSynapticMesh. Zone0 видит только неизменный cue64.
Zone1 получает высокоразмерный M interaction. **Единственные входы
в MESH — реальные somatic spikes двух зон**, не сырое M, HKB readout,
SDR или logits. Шум/фон выключены для причинного сравнения, все
receiver parameters и начальные физиологические тензоры пинированы;
никакой plasticity/decoder update, mesh.total_updates=0.
State dynamics/homeostasis остаются native, одинаковые исходные условия
для каждой новой receiver instance.

## M14 — независимые source worlds, M-only A -> B -> A

2 независимых source geometry worlds seed2046/256 и seed2048/512
(shared ExperienceCore и actual VASA candidate geometry), 3 receiver
seeds ×4 predeclared drive amplitudes 6/12/24/48. Источник B корректирует
одно значение двумя независимыми свидетелями; промежуточный конфликт
**не получает semantic drive**. Query, cue64, frozen Θ, начальное
состояние и веса не меняются. Отдельные arms: historical frozen M,
заново удостоверенное A, protected knowledge другого субъекта,
blocked vs cue-only, explicit flat control.

| Native receiver mode | Matched panels | A/B different spike trajectory | A/B different MESH trajectory | Changed spike cells in M zone | Changed spike cells in cue zone |
|---|---:|---:|---:|---:|---:|
| Stock DendriticTree default (uncentered) | 24 | 24/24 | 24/24 | 2162 | **0** |
| Existing opt-in centered basal drive | 24 | 24/24 | 24/24 | 7367 | **0** |

24/24 stock A and B have actual eventful spikes, total counts equal
(phase/timing differs; saturation caution). Centered A and B both
eventful in 23/24 panels, one corrected B eventless — legitimate
negative result, do not cherry-pick only high dose. Each mode 10 arms
×24×32 native 1 ms tick cycles = 7680 cycles; 2 neuronal zones update per
cycle. Every panel has bitwise equal dendrite/neuronal spikes/MESH/ATP
simulation traces for A/frozen, A/restored, protected before/after,
blocked/cue-only and both flat controls. Exact initial/weight pins.
This is isolated physiological causation, not a proof of learned
semantic decoder or true metabolic energy saving.

## M15 — actual native BPE source-qualified input through same pathway

Same actual M12/M13 grammar/affordance/mention chain: GPT2 BPE native
CompositionalVSABPEEncoder unchanged; actual one-shot multi-token
utterance view sequence, source-qualified predicate and two grounded
identity spans. **Separate independent mention observations** from
corrected sense fact sources. Grammar digest, predicate lexical pins,
mention registry and frozen relation Θ held fixed. VASA observation
view is the synthetic external sensor view of the controlled shared
world, not a real-life sensory measurement. Only current qualified
joint read supplies latent; no role hypotheses can be factual input.

2 fresh controlled worlds seed17759/256,17761/512 ×2 physical receiver
seeds×2 amplitudes (6,12), 8 panels. Source qualification states:
inferred → disputed_field → inferred → inferred (old A restored by
new source evidence). **8/8** A/B actual spike trajectory differences,
8/8 MESH differences, 224 changed spike cells from M zone and zero
from fixed cue zone. 8/8 bitwise equal frozen A, restored A, unrelated
protected role/fact, blocked/cue-only, flat equivalent controls across
all four logged trace lanes. All A/B memory zones eventful. 2560 more
native tick cycles (two zones per tick), no weight updates. No direct
mesh injection, no full Flat decoder, output not language.

Total M14+M15: 56 matched panels, 17,920 isolated 1ms tick cycles
(35,840 actual zone update calls), 55/56 both A/B eventful, protected
retention/frozen/block/flat controls all exact. Independent flat
equal-information field gives the SAME latent/native traces, so this
does **not** prove HDC superiority; it proves actual source-qualified M
content can causally affect real physical neural events and MESH via
the intended path while preserving fixed cue and weights. Need next
actual BPE-derived geometric acquisition and full native owner training/
corpus tests; no production activation.

Reproduce:

    export OPENBLAS_NUM_THREADS=1
    python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_native_m_read --out stock.json
    python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_native_m_read --centered --out centered.json
    python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_native_grounded_m --assets <GPT2-root> --out grounded.json
