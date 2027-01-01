# BLUE Temporal-Relational Readout — компактные моменты и локальные траектории

**Статус:** отделённый эксперимент обработки наблюдаемой физической ленты; не модификация native MESH, SLL, W или VSA/HKB/GOA. Исторический источник реальных окон — Blue `dabe7358984b0e4802c08f463c647461609d8102`, точный native source tree `f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3` (NKB2/RACR не подменял). Новых физических тиков **0**: повторно использованы уже измеренные окна, не заявляется новый semantic gain. Native trained receiver не доступен здесь. Исходная реализация `temporal_readout.py` сохраняет ширину afferent block 64D; никакой скрытой многовекторной выдачи в decoder.

## 1. Механизмы

Вход: `x[t,z,64]` (grounded mass × local afferent), последовательные физические ticks, наблюдаемая роль конкретной доставки или явное отсутствие, optional observed CA3 signed projection. `Tape` хранит неизменяемые bytes в отдельном экспериментальном readout; не выдаёт/не продлевает lease, не создаёт физического тика или HKB-страницы. CA3 fingerprint никогда не преобразуется в pseudo-vector. `project_ca3` требует реальный конечный 64D вектор и явно переданную фиксированную или FIT-only ось; `None` — нейтральное отсутствие контекста.

- `sum_unit`: существующий нормализованный sum (с общей фиксированной координатной перестановкой для честного отдельного linear probe); `sum_raw`: ненормализованная сумма. Оба теряют порядок.
- `sum_kernel`: вычислительно matched вариант raw sum через ту же 4×16 dense contraction. Контроль без дополнительного временного сигнала.
- `bin4`, `moment4`: четыре 16D блока, один фиксированный общий координатный partition; четыре интервальных окна либо bounded полиномиальные моменты DC/linear/quadratic/cubic. Не четыре отдельных 64D вектора.
- `role_context`: unmodulated DC, linear moment, локальный role contrast, context×direction. Роль — наблюдаемый label доставки, не целевой ответ; fallback и отсутствие роли получают 0 в role channel. `role_shuffle`: тот же бюджет и фиксированная перестановка role coding, **не** независимое уничтожение всей role information. `random4`: matched случайные временно-зональные коэффициенты, общий DC.
- `directed_local`: 32D DC + linear, 32D амплитудно-гомогенная направленная локальная coincidence `a_t * roll(a_{t−1}) − a_{t−1}*roll(a_t)`, безопасный scale `max(abs(x))`. `static_local`: те же операции с внутритиковой перестановкой вместо предыдущего состояния. Это **компонентная гипотеза** локального нелинейного оператора, не измерение дендрита; не выдавать за действующее native dendritic computation.

Все 64D outputs сравниваются с одинаковыми обучаемыми linear probes: 4×(64+1)=260 ridge weights +128 scalars FIT-only standardizer. Одинаковая CAL сетка λ, zero trainable projection params, один фиксированный seed partition, никакого увеличения словаря. Для T=8,Z=2 linear dense kernel (`sum_kernel`, `bin4`, `moment4`, role/random) — 1024 products, 960 reduction additions (ещё общий scalar scaling, gate materialization/indexing не включены). Native raw sum может вовсе не умножать; нельзя считать его стоимостью dense kernel. Pair family directed/static — 2048 products, 960 reduction additions, 512 pair subtractions; сравнение внутри этой семьи равновычислительное по арифметике, **не** равно linear family. Диагностический CPU wall Python измерен в `benchmark.json`, не hardware joules/latency claim. Фиксированные таблицы/перестановка кэшируются, значения остаются read-only.

## 2. Синтетические source-disjoint component probes

8 независимо seeded worlds, каждая 2 FIT / 2 CAL / 2 HELD / 2 SHIFT независимых source groups, в каждом split 256 rows. Всего 2048 HELD и отдельно 2048 SHIFT, **1024 пары** exact-identical-sum reversal на каждом held split. Для каждого базового примера факториально контрбалансированы order, global amplitude, присвоение наблюдаемых ролей к двум разным содержательным шаблонам и context sign. FIT learns linear probes, CAL выбирает только λ, HELD/SHIFT не используются для подбора. SHIFT: оба пакета сохраняют total amplitude, но исполняются на двух irregular ticks с промежутками (а не на двух заранее фиксированных последовательных парах тактов). Синтетический observation-role/context deliberately predicts task, поэтому это доказательство разделимости и устойчивости представления, **не понимание смысла**.

| 64D readout | HELD order % | amplitude % | role-relation % | context-order % | SHIFT order % | SHIFT amplitude % | SHIFT context-order % | both correct exact-sum HELD / SHIFT (1024 each) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sum_unit | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 0 / 0 |
| sum_raw/kernel | 50.00 | 80.47 | 50.00 | 50.00 | 50.00 | 83.20 | 50.00 | 0 / 0 |
| bin4 | 100.00 | 84.96 | 50.00 | 50.00 | 87.50 | 82.81 | 50.00 | 1024 / 768 |
| moment4 | 100.00 | 84.38 | 50.00 | 50.00 | 89.45 | 81.64 | 50.00 | 1024 / 816 |
| role_context | 90.43 | 84.38 | 100.00 | 89.06 | 83.20 | 84.18 | 81.25 | 828 / 680 |
| role_shuffle | 90.04 | 86.04 | 100.00 | 89.06 | 85.55 | 88.09 | 81.25 | 820 / 728 |
| random4 | 100.00 | 68.36 | 50.00 | 50.00 | 75.39 | 75.20 | 50.00 | 1024 / 688 |
| directed_local | 91.99 | 80.86 | 50.00 | 50.00 | 94.92 | 81.25 | 50.00 | 860 / 920 |
| static_local | 90.62 | 83.40 | 50.00 | 50.00 | 89.45 | 90.43 | 50.00 | 832 / 808 |

Значимые ограничения: random time gate также решает все фиксированные order pairs; выигрыш moment в устойчивости к timing shift (89.45 vs 75.39%), не уникальное превосходство по fixed task. Directed local лучше static sham в SHIFT order (94.92 vs 89.45%), но заметно хуже static по shifted amplitude (81.25 vs 90.43%); universal promotion не обоснован. Role + context действительно делают независимые наблюдения линейно доступными, но фиксированная перестановка role coding столь же эффективна, преимущества «канонической роли» не доказаны. Отдельно маркировать понимание роли vs чтение externally provided typed observations.

## 3. Реальные исторические окна и streaming parity

`actual_receipts.py` повторно проверяет earlier raw bytes и `check_prefix` из dabe735. 6 pairs трёх full-vocab owner (13253,13259,13261), из них 4 balanced amplitude vs permuted; 192/192 реально использованных basal afferents совпали, direct page deliveries 96, явный `source` fallback 96. Для полных x вызван тот же `grounded_zone_trace` на exact captured bytes с настоящими tick IDs, zone tags, spikes, FF. Также отдельно вычислена диагностическая линейная часть `actual_delta × observed local MESH mass`; не утверждается, что это изолированное причинное влияние на клетку. CA3 actual vector в receipts отсутствует, поэтому role_context использует neutral context; новизна/полезность не выводятся из hash.

| Method | Mean relative L2: offline reverse second wave | Mean relative L2: actual amplitude arms (full grounded) | Mean relative L2: actual measured-delta tape |
|---|---:|---:|---:|
| sum_unit | ≈0 | .002566 | .068068 |
| sum_raw/kernel | ≈0 | .002573 | .108401 |
| bin4 | 1.046700 | .003978 | .110241 |
| moment4 | .367210 | .003322 | .107241 |
| role_context | .214132 | .003212 | .111078 |
| role_shuffle | .214809 | .003218 | .105884 |
| random4 | 1.117683 | .003295 | .108791 |
| directed_local | .166801 | .002788 | .110423 |
| static_local | .150533 | .003129 | .115251 |

Relative L2 = L2/ max(norm A,norm B). Offline reversal только переставляет наблюдённый numeric tape, не фальсифицирует native frame chronology; никогда не передаётся организму. Все ненормированные методы точно сохраняют гомогенность при ×0.5 (натуральная физическая амплитуда); sum_unit теряет масштаб. Размер относительной разницы не является метрикой качества токена или правильности ответа; random gate здесь наиболее чувствителен к reversal, что само по себе **не преимущество**. Исторические native full outputs были пустые learned EOS.

`MomentStream` работает на одном окне с явным bound 1..16 ticks, 1..64 зон, строгий contiguous physical tick, refuse missing/duplicate/stale/closed, ровно один `finish` (это финализация detached feature accumulator, **не** `Window.finish`). Сохранены только 64 FP64 accumulators =512 B вместо full grounded numeric tape 8192 B при 8×2×64 (16× меньше накопительного буфера); 768 B immutable process-shared tables (4×8 coefficient bank + 64 indices), transient one-zone product 512 B. Это не включает upstream immutable PrefixReceipt provenance, input/publication snapshots, Python overhead и backend RAM. Не утверждаем выкидывание исходных физ. receipts. Work same as moment4 kernel, canonical reduction порядок ticks→zone. Независимый материализованный batch reference exact byte parity **24/24 real x и delta tapes** и 8 fixed projection permutations в regression; max абсолютное расхождение optimized `einsum` с canonical sum на actual tape 2.776e−17 (FP64 порядок суммирования), **не** битовая parity этой альтернативной оптимизированной реализации. 11/11 regressions PASS.

## 4. Решение / следующий стык

Рекомендуется bounded MomentStream как дешёвая opt-in альтернатива преждевременному summation только после shared native integration approval. Кандидат пока не совместим с замороженным W как drop-in: 64D ширина совпадает, но координатное значение меняется; не подменять native decoder features. Сначала пройти exact default/no-session parity, затем matched current receiver with qualified restore, one same-clock final projection, проверить old answer retention и lexical distinct suffix + natural EOS в независимых seed. Role/context и directed products требуют отдельной квалификации, отказы и fallback остаются видимыми. Не дублирует ASAP policy, GOA/NKB, HKB authority либо основной agent dendritic operators. Указанная разница source-preserving представлений не является новым приобретённым знанием.

## Воспроизведение

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -v test_temporal_readout.py
python -B benchmark.py --output benchmark.json
# Use pinned dabe735 previous release files + exact native checkout:
PYTHONPATH=/path/to/pinned_checkout:/path/to/this_dir python -B actual_receipts.py \
  --receipts /path/to/blue_single_physical_window/receipts \
  --release /path/to/blue_single_physical_window \
  --output actual_receipts.json
```

Python 3.12.16/NumPy 2.3.5; actual replay Torch 2.16.0+cpu. Synthetic results detached on CPU; no Colab/GPU claim for this task. All receipts here are aggregated (no private upstream checkpoints/W/physiology copied). Wall seconds vary by machine; accuracy, seed splits, arithmetic and parity deterministic.
