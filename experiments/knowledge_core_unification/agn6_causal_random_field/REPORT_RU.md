# AGN-6 — Addressable Causal Random Fields & Stochastic Neurodynamic Reproducibility

База `40d3ff4f77f153fc62f26bf903841da51b3faa60`, native tree `9358e3951e07ea2ecfe53f6776d7373780f39ed5`. Продолжение AGN-5C, не новый HKB, SLL, ASAP, MESH или механизм защиты весов. Ни один файл `ziwago/` не изменён. Физическая квалификация запускается отдельной opt-in CI; до завершения не заявляем физическую переносимость AGN-6.

## 1. Зачем новое случайное поле

AGN-5C причинно локализовал зависимость физических спайков от CPU/GPU background RNG и показал 40/40 matched spike identities при общем фоновом сигнале против 18/40 stock, **при выключенной OU-стохастике сомы**. Но прежнее адресование `x=permutation(i+fold32(SHA(seed,zone,tick)))` допускает систематическое повторное использование входных адресов одной и той же перестановки. Разные ключи со смещением могут перекрывать целые группы нейронов. Это не просто ожидаемые совпадения квантованных output values.

Точное измерение объединения интервальных адресов старого оператора, 8 зон × 512 нейронов × 10 000 тактов, 4 свежих seed (арифметика, не физические тики): **748 243 повторно использованных адреса из 163 840 000**, приблизительно .457%; один случай идентичного начального адреса всей группы. Новый counter layout инъективен внутри одного owner root: block32 + physical clock64 + stream8 + zone24 = 128 bits. Philox4x32-10 переставляет полные 128-битные блоки, а не сдвигает общую 32-битную таблицу. Не утверждаем бесколлизионность отдельных 32/24/16-битных выходов или статистическую независимость всех PRNG outputs.

## 2. Реализация

- `random_field.py`: immutable versioned Field, 64-bit key; domain-separated Background / Somatic OU / reserved synaptic-release (последний НЕ подключён). Четыре слова на блок, произвольные offset, независимость от порядка и пропуска неактивных зон. Не требуется хранить позицию RNG или тензоры на каждый тик. Signed int64 multiplication split на 16-bit limbs, без аппаратно-зависимого overflow; uniform из 24 старших битов точно FP32. Независимый scalar oracle и известный zero vector.
- OU использует симметричную 65536-entry FP32 midpoint inverse-CDF lookup (256 KiB общая таблица, pinned SHA). Таблица имеет variance .9999797193, max |z| 4.324919, теоретический CDF midpoint error ≤1/131072 до округления fp32. **Это приближение непрерывной N(0,1)**, хвосты обрезаны; не выдавать его за bitwise эквивалент native torch.randn. Политика запрещает неизвестную версию/таблицу и не мигрирует автоматически topology/layout. CPU NumPy и Torch device arithmetic имеют одинаковые целые адреса; CUDA проверка только при фактически доступном устройстве.
- `native_scope.py`: ограничивает вмешательство ровно двумя существующими callsites CorticalColumn.step/background и USNeuronPool.step/OU; сохраняет текущую метаболическую вероятность Bernoulli, родную OU retention, chemical SNR, sigma, native V/thresh/refractory. Не форсирует спайки. Отдельный exclusive scope, исключительное восстановление функций, duplicate/missing receipt guards. Вмешательство в shared global Python methods годится только для отдельного research process; не production API.
- `native_qualification.py`: fresh actual owners с enabled OU, одинаковые native cues и начальное состояние, ordinary one-tick integrated life.present_fast, пять arms plain/observe/portable_bg/portable_both/portable_restart. Точные actual clock/spike/MESH/weight/rollback receipts; split реконструирует Field из JSON в середине непрерывной траектории, это **не** доказательство полного persistent checkpoint restart.
- `compare_devices.py`: отдельно сопоставляет фактические matching CPU/CUDA receipts. Нельзя считать CUDA выполненной при отсутствии устройства. MESH float bits оцениваются отдельно от конкретных спайков и final source.

## 3. Выполненная локальная квалификация

`MATH_LOCAL.json`: 4 независимых seed × 1 048 576 FP32 uniform и столько же normal = **8 388 608** выборок. Uniform mean .499679–.500067, variance .083156–.083369; normal mean −.000544–.001679, variance .997907–1.003284; Bernoulli(.012) .011930–.012097. Максимальный |r| по проверенным temporal/zone/neighbor/lag17/cross-stream/event-vs-OU = .001994. Это ограниченный statistical panel, не BigCrush/PractRand и не доказательство semantic learning. 6/6 локальных numpy contracts PASS, Torch parity пропущен (локальный Torch отсутствует); отдельный CI запускает Torch, scoped cleanup и actual physical tests. CPU sampled math ~1.29–1.33 s/seed в данном sandbox на пару потоков; не end-to-end speed или энергия. 0 физических тиков локально на момент создания отчёта.

## 4. Воспроизведение

```bash
P=experiments/knowledge_core_unification
Q=$P/agn6_causal_random_field
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$Q:$PWD/$P/agn3_phase_contrast:$PWD/$P/agn4_local_causal:$PWD/$P/agn4_cycle_followup"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s "$Q" -p 'test_*.py' -v
python "$Q/qualify_math.py" --output "$WORK/math.json"
python "$Q/native_qualification.py" --seed 19201 --columns 4 --neurons 64 --ticks 16 --output "$WORK/cpu.json"
# Только на реально выделенной CUDA, в том же software image:
python "$Q/native_qualification.py" --seed 19201 --columns 4 --neurons 64 --ticks 16 --device cuda --output "$WORK/cuda.json"
python "$Q/compare_devices.py" "$WORK/cpu.json" "$WORK/cuda.json"
```

**Решение:** новый механизм только research opt-in. Следующие gates: actual stochastic native replay на двух независимых owners, device parity в одном software image, long-tail/timing/lag and persistent native checkpoint tests, затем role/context view paired contrast under common stochastic fields. Не заменять текущую физиологию до подтверждения; разделить возможность точного causal experiment и улучшение обучения/языка.
