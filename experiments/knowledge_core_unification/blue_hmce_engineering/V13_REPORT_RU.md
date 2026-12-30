# V13 / V13b — точная packed оптимизация фактического R11 transition bridge

## Что меняется и что не меняется

Frozen R11 `transition_bridge.py` (SHA
904f87f7a7f572b9f5987ea9eb190656dec5cb66f36de4e5f03da2c524e70f8a)
**уже** хранил sparse edge support и веса packed, выполнял gather
для одиночного prediction. Поэтому оптимизация не приписывает себе
изначальную разреженность. Основные ненужные издержки были при
update/adapt: dense матрицы old/new, full outer и копия bytes для SHA,
Python поиск каждой свободной координаты. V13 оставляет те же int64
индексы, FP64 значения, источник/порядок edges, seed и пороги.
Неизменны накопление **каждой** корреляции (dense) и дозированное
обновление .02. Один reusable dense scratch обслуживает full
outer/correlation, точный row-major represented difference norm,
operator SHA без дополнительной bytes-копии и candidate ranking.
Vectorized argmax использует тот же first-smaller-column tie break,
weakest edge first, прежнюю корреляционную границу 1.15 и |w|≤.025,
нулевой вес новых edges. Инференсный matrix() возвращает независимую
копию. Inference-only workspace можно освободить явно.

Это fixed/adaptive sparse; low-rank dense и другие R11 файлы не
изменены. Тренировка остаётся O(Nout×Nin) по полному корреляционному
свидетельству и полному хэшу/норме represented operator. O(Nout×width)
для индивидуального prediction. Никакая latency/energy экономия всего
организма не заявляется.

## Exact gates

6/6 базовых компонентных тестов и 2/2 revised batch PASS.
Проверено полное побайтовое равенство исходных матриц, support/value/
correlation и всех фактических update/adapt receipt, deterministic
tie/reallocation, zero-gradient failure, independent return/no alias.
Первоначальная идея batch advanced indexing **не** прошла 2 теста
(страйд, другой FP reduction); исправлена на C contiguous np.take
с тем же порядком суммирования. Не сравниваем approximate outputs как
exact. Исходный R11 не редактирован.

**Исторический replay всей опубликованной R11 primary sparse части:**
32 независимых runs (включая CAL schedule trials), 65,536/65,536
побайтно совпадающих rounded update receipts, 512/512 structural
receipts, 64/64 operator panels, 27,648/27,648 обычных и
27,648/27,648 reverse-order prediction vectors, 1,691 точная
структурная замена. Literal source features и measured transition
заново извлечены из исходных строк, только FIT на writer. Dense
8,192 writes заведомо исключены из этой конкретной sparse
оптимизации; никаких новых данных R11 для доказательства интеллекта.
`historical_exact_replay.json` сохраняет полный набор per-run SHA
и независимые counters.

Дополнительно два fresh seeds ×5 размеров×2 modes: 2,048/2,048
update matched replay, 16,553/16,553 actual edge replacements,
byte exact per-step state и результаты. Три interleaved timing
repetitions на конфигурацию также сверяют весь trajectory SHA.
Все receipts архивированы с raw SHA/index.

## Реальный CPU профиль

1 OpenBLAS/OMP thread. CPU process-time, wall time отдельно.
3 repetitions, median, каждый one-step timing включает **всю**
корреляцию, истинные dose measurement и operator hash; adapt
включает resetting, structural displacement и SHA. Каждые восемь
steps — actual adapt boundary в этом stress benchmark. Учтена
реальная плотность width/nin, а не только число параметров.
Профилирован synthetic changing law для нагрузки (не native efficacy).
В режиме 64→64 для **инференса** взяты 64 известных разных
source occurrences из actual stock seed3461 archived selected q:
36 уникальных физических векторов, exact file/receipt SHA; они
не использованы при обучении bridge, только realistic batch1/64 query.

| Вход→выход / width (density) | update µs R11→V13 | adapt µs R11→V13 | общий CPU speedup | batch1 µs R11→V13 |
|---|---:|---:|---:|---:|
| 32→8 /10 (31.25%) |36.7→36.7|119.5→49.9|1.20×|3.7→3.7|
| 64→64 /10 (15.63%) |88.0→86.8|1284→127.9|2.41×|7.1→7.6|
| 256→64 /12 (4.69%) |203→183.7|4088.6→215.7|3.39×|6.7→7.1|
| 1024→256 /16 (1.56%) |5432.2→2337.3|83095.1→2536|5.97×|18.2→17.5|
| 2048→512 /24 (1.17%) |15480.4→9338.7|252172.3→9173.2|4.58×|37.5→37.8|

Таблица adaptive. Fixed отдельно в raw summary: total speedup
0.96,1.37,1.08,2.22,1.69×; маленький fixed не ускорился.
Одиночный query уже был packed, практически нулевой выигрыш.
Dense cached BLAS в малых shapes может быть существенно быстрее
batch (actual q64 18.9µs против exact packed190µs), но output не
**побайтно** равен ни в одной конфигурации,
max |difference| ~6.9e−18–1.7e−16; для исторического точного
контракта это иной арифметический путь, не proxy equivalence.

Memory (NumPy/Python tracemalloc actual allocated peak,
не process RSS). Adaptive update/adapt peak R11→V13:
0.017→0.013 MB, 0.185→0.144 MB, 0.682→0.409 MB,
10.609→4.400 MB, 42.286→17.373 MB. При 2048→512 peak −59%,
но **resident warm arrays** 8.626→16.974 MB из-за постоянного
reusable scratch; нельзя заявлять уменьшение постоянного состояния.
При release scratch остаются packed edge weights/indices +
dense correlation. Full profile arrays/trace, per-step counts,
CPU and wall trials сохранены; process peak RSS104,268KiB,
не whole-organism memory.

## V13b: bounded cache batches — исправление реального отрицательного результата

Первый V13 batch64 ускорился на 32/64/256, но при 1024→256
adaptive **0.50×** scalar loop (практически 2× медленнее).
Причина предполагается в большой gather/product memory traffic;
не доказана аппаратная cache causality. V13b отдельный variant,
статическое 128KiB FP64 product/gather tiling, multiply in place,
fallback к точному scalar loop при ≥64KiB одной строки (без
source-based decisions). Все результаты побайтно совпадают.

Fresh seed8623, 5 interleaved repetitions, 9 shapes (5 primary +
4 fresh), CPU medians and ranges ниже, exact batch64. MB —
реально выделенный tracemalloc peak (output included), не RSS.

| Shape | scalar R11 µs | V13 initial µs | V13b bounded µs [min,max] | bounded/R11 speed | initial→bounded peak MB |
|---|---:|---:|---:|---:|---:|
|32→8|265.5|27.6|27.6 [27.4,28.2]|9.63×|.129→.088|
|64→64 actual q|511.6|199.3|206.2 [194.6,223.5]|2.48×|.649→.353|
|256→64|455.6|185.6|203.4 [201.2,208.4]|2.24×|.882→.292|
|1024→256|1075.8|2041.8|924.3 [862.7,1069.4]|1.16×|4.392→.394|
|2048→512|2396.4|2098.6|2518.7 [2321.3,3142.9]|0.95×|8.521→.542|
|48→16|274.4|42.7|42.7 [41.1,45.4]|6.43×|.206→.141|
|128→128|673.1|390.5|425.1 [384.8,820.3]|1.58×|1.701→.312|
|768→128|757.7|418.4|453.2 [436.8,487.9]|1.67×|2.230→.329|
|1536→384|1920.1|1353.5|1870.1 [1511.7,2771.7]|1.03×|8.062→.443|

Важно: V13b не универсально быстрее исходного V13. Большие
1536 и 2048 теряют часть скорости за bounded allocation.
При 64→64 bounded peak353kB против исходного packed scalar84kB:
экономия относительно batch V13, **не** scalar. При 2048 scalar
fallback почти такой же peak и скорость, различия ~5% вероятно
variation, нельзя заявлять прирост. При проблемном 1024 размер
(2.21× initial, 1.16× scalar, 11× меньший peak initial)
получен полезный компромисс. Для максимальной native batch1
производительности исходный exact gather остаётся; batch controls
не включаются автоматически в организм.

## Воспроизводимость

Из blue_hmce_engineering, Python CPU venv / NumPy, OPENBLAS_NUM_THREADS=1
и OMP_NUM_THREADS=1:
```bash
python -m unittest -v test_packed_bridge_v13.py test_packed_batch_v13b.py
python benchmark_packed_v13.py --out /tmp/blue-v13
python benchmark_batch_v13b.py --out /tmp/blue-v13b
python replay_r11_v13.py --out /tmp/blue-v13-replay.json
```
V13 frozen code and outputs, archive source SHA and dependencies pinned.
No new full native owner, no core integration, no main/shared/peer branch changes.
