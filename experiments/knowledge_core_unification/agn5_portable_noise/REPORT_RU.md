# AGN-5C — причинный источник CPU/GPU невоспроизводимости и переносимый background stream

Продолжение [AGN-5A](../agn5_causal_event_geometry/REPORT_RU.md) и [AGN-5B](../agn5_role_device_research/REPORT_RU.md), pinned native base 8024635c78d04458820556ed175eec16661dd384. Смена устройства не является сама по себе научным доказательством уровня организма или осмысленного выбора токена. В AGN-5B локализованы отличающиеся native background conductances ~0.08 уже с первого физического тика, при одинаковом входе и весах; разные спайки возникают на тиках 3/4, затем усиливаются рекурренцией. Нативный код `ziwago/cortex/column.py` вызывает `torch.bernoulli(bg_rate_per_tick, generator=generator_for(..., device))` независимо от отключения somatic `stochastic` flag. `ziwago/core/local_rng.py` содержит per-owner/per-device streams с одинаковым seed, но разным генератором устройства. Кроме того, native PV binary `topk` может разрешать равные значения в различном порядке. Проверили **причинные** абляции, а не только наблюдение.

## 1. Causal intervention, реальные 4096 нейронов

На одном официально выделенном бесплатном Tesla T4, same Torch 2.14.1+cu130 на CPU/CUDA, immutable CPU-locked cues, native cortical/MESH weights и физические часы. Два независимых seeds, один и тот же порядок презентаций внутри каждой CPU/GPU пары. Только изолированное исследование exact column callsite. Native режим дополнительно фиксирует реальные background event и PV selections. Common background сохраняет rate каждого текущего нейрона и Бернулли-распределение, но использует общий CPU-сгенерированный uniform, keyed seed/zone/clock, затем переносит событие на устройство. Stable PV — отдельно одинаковое стабильное разрешение бинарных top-k ties. Both — оба. Scope закрывается и восстанавливает оригинальные `torch.bernoulli`/`Tensor.topk`; никакого отключения шума, forced spikes, изменения порогов, native weights или production default. Соматическая OU-стохастика выключена в этой конкретной детерминированной абляции, фон остаётся активным.

Seed19017, 24 actual ordinary native ticks на устройство/режим, 8×512:

| Метод | CPU/GPU exact spike identity | Exact spike count | Exact final MESH source | Exact background event mask / common zone slots | Exact PV targets |
|---|---:|---:|---:|---:|---:|
| native | 16/24 | 17/24 | 19/24 | 0/48 | 0/48 |
| stable PV only | 16/24 | 17/24 | 19/24 | 0/48 | 48/48 |
| **common background only** | **24/24** | **24/24** | **24/24** | **48/48** | 0/48 |
| both | **24/24** | **24/24** | **24/24** | **48/48** | 48/48 |

При одинаковом input hash/weight hashes и совпадении всех active routes именно общий background event stream устраняет различия native spike identity/final source в данной серии. Одно только tie handling не даёт эффекта; даже различающиеся PV targets не предотвращают exact spike identity при общем background в этой fixture. Это причинное подтверждение одного конкретного механизма аппаратно-зависимого расхождения, **не** универсальная гарантия воспроизводимости всех стохастических путей, либо правильности последовательности токенов. MESH float state hash остаётся совпадающим лишь на 3/24 (vs native 3/24); final source и spike events, а не bitwise float state, здесь качественно восстановлены.

Seed19121, отдельная 16-tick проверка: native 2/16 exact spike identity,9/16 spike count,4/16 final source, первая разница на тике3; both 16/16 для spike identity/count/final/route и 32/32 для фоновых масок и PV targets. Независимые common-only/stable-PV-only прогоны — в итоговых receipts; смотрите следующий раздел.

## 2. Инженерный кандидат: portable stateless background RNG

Предлагаем отдельный device-neutral counter stream для фонового Bernoulli, основанный на semantic `(root_seed, zone, physical_clock, neuron_index)`: 32-битная целочисленная permutation со строго ограниченными signed int64 промежуточными произведениями, точное преобразование 24 старших битов в FP32 uniform. Не нужен CPU→GPU array copy для общего потока. Никакой криптографической стойкости не заявляется; также не доказана статистическая независимость длинной последовательности, требуется расширенная проверка. В native scope новый режим сравнивается без изменения production defaults. Не подменяет OU и другие stochastic sources; необходимо иметь отдельно версионированный option и сохранить нативный stochastic distribution, checkpoint semantics и старое поведение по умолчанию. Изолированные тесты проверяют детерминированное повторение, распределение и восстановление original methods. Отдельная CUDA arithmetic проверка не считается физическими тиками.

### Independent cause replication and portable result

Seed19121 (16 ticks, full 8×512): common background **alone 16/16** exact spike pattern/count/final/route; background mask32/32 exact, PV targets0/32. Stable PV alone remains native2/16 spike identity,9/16 spike count,4/16 final; PV targets31/31 common active zones, background0/31. Таким образом, **два независимых seed, native baseline 18/40 точных physical patterns и 23/40 final source против 40/40 обоих после общего background**. 80/80 фоновых event masks совпали; stable PV отдельно не исправил ни один из этих исходных результатов. Причина локализована и причинно проверена на полном 4096-neuron owner, в текущем детерминированном soma-fixture. Не делаем вывода о языковом качестве или полной аппаратной переносимости всех stochastic pathways.

Portable on-device candidate на **двух** seed (19017/19121, 12 ticks на устройство/seed): **24/24** native spike identity/count/final/route на CPU↔CUDA, 48/48 actual background masks, PV targets всё ещё различаются. MESH float bits не полностью совпадают (5/24); это отдельное направление deterministic reductions. Отдельная detached CUDA проверка **1 048 576/1 048 576** uniform samples bitwise identical CPU/GPU (4×262144), mean .49970–.50018, variance .08323–.08338, rate threshold .012 дал 12 622 событий (1.2037%), |adjacent correlation| ≤ .00149, |cross-tick correlation| ≤ .00476 в данном коротком тесте. Не доказательство качества длинного PRNG, но демонстрирует работоспособную переносимую арифметику без матричного CPU→GPU копирования. Тесты scope cleanup, CPU repetition и basic distribution **3/3** PASS. Новый stream — opt-in исследовательский кандидат, native `local_rng.py` не изменялся.

## Итог часового цикла

- AGN-5A — 30 129 actual CPU ticks, 38 complete receipts.
- AGN-5B — 26 589 actual integrated ticks (25 115 CPU, 1474 CUDA), 59 complete receipts.
- AGN-5C — 553 actual integrated ticks (184 CPU, 369 CUDA), 21 полная физическая receipt и отдельная нулевая по physical ticks portable arithmetic receipt. Включает ещё 185 verified CUDA ticks отрицательной search-replay проверки на seed18961, ни одного нового различия. Все прочие failed/partial/smoke исключены.
- **Всего 57 271 фактический integrated physical tick: CPU 55 428, Tesla T4 CUDA 1 843. 118 полных физических receipts + 1 отдельная math receipt, 15/15 focused regression tests.** Не считать арифметические предложения или выбранные posthoc события независимым большим обучением.
- Ask to Test #22 открыт (91 комментарий, новых запросов нет). Только research folders в `multidimensional`; main, HKB, SLL, ASAP, MESH weights, checkpoints/native defaults не изменены. Вся private OAuth информация вне репозитория.
- Одна Free Colab runtime использована для реального тестирования, затем её удаление подтверждено официальным API; других пользовательских ноутбуков не затронуто, ни одна платная аренда не запрошена. Незавершённые более длинные fixture sweeps исключены; compute_status содержит фактические возвращённые статусы и тайм-ауты.

**Приоритет на следующий этап:** 1) отдельная versioned portable RNG policy с независимыми semantic streams background/OU/synaptic release и долгой статистической квалификацией, checkpoint/restart invariants, CPU/GPU parity; 2) роль O/R/OR и независимая контекстная специализация, далее native semantic receiver; 3) screened exact search, retained native outputs; 4) соотнести ресурсы с реальными native latency. Не менять производственные механизмы без отдельных регрессий и одобрения интеграции.

## Reproduction

Из pinned checkout, зависимости и support paths как в AGN-5A/B:

```bash
P=experiments/knowledge_core_unification
A=$P/agn5_causal_event_geometry
B=$P/agn5_role_device_research
C=$P/agn5_portable_noise
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$C:$PWD/$B:$PWD/$A:$PWD/$P/agn4_local_causal:$PWD/$P/agn3_phase_contrast:$PWD/$P/agn4_cycle_followup"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$C" -p 'test_*.py' -v
python "$C/rng_aggregate.py" "$C/receipts/"*.json.xz --output "$WORK/aggregate.json"
xz -dc "$C/AGGREGATE.json.xz" | cmp - "$WORK/aggregate.json"
for d in cpu cuda; do
  for m in native common_bg stable_pv both; do
    python "$C/device_random_control.py" --seed 19017 --device "$d" --mode "$m" --ticks 24 --output "$WORK/19017_${d}_${m}.json"
    python "$C/device_random_control.py" --seed 19121 --device "$d" --mode "$m" --ticks 16 --output "$WORK/19121_${d}_${m}.json"
  done
  for s in 19017 19121; do python "$C/device_random_control.py" --seed "$s" --device "$d" --mode portable --ticks 12 --output "$WORK/${s}_${d}_portable.json"; done
done
python "$C/portable_rng_bench.py" --seed 19017 --output "$WORK/portable_rng_math.json"
(cd "$C" && sha256sum -c SHA256SUMS)
```
