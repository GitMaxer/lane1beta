# Native width64: joint role-injective coverage, structural ceiling и пределы пользы

**Итог: структурная проблема stride устранима, но не доказана польза сложного joint-optimizer сверх полного покрытия и инъективности.** Случайные injective hashes уже почти всегда дают полное покрытие; более ровная геометрическая occupancy не гарантирует лучшую фактическую Gram/condition. Рекомендация: random-injective + дешёвая проверка full pair-sum coverage перед допуском новой immutable generation, без нового native прогона и без hot rehash.

## Исходный фактический контракт и причина

Actual HMT14/native hybrid sketch bank: p01=(24,24), p02=(24,16), p12=(24,16), abc=(64,16), **каждый width64**, все четыре подписанные таблицы вместе **1872B**. ABC получает уже сжатый p01 после Bridge Phase; это не полный обратимый тройной тензор. Отдельно проверены архивные qualification owner14231/14233: 24 exact hash AND sign maps (2×3 arms×4 sketches), signs побитово совпадают также между arms относительно stock. Фактическое native qualification pair-sum coverage:

| Method | p01 | p02 | p12 | abc |
|---|---:|---:|---:|---:|
| Stock 14231 | 64 | 63 | 64 | 64 |
| Stock 14233 | 64 | 64 | 64 | 64 |
| Random-injective (оба) | 64 | 64 | 64 | 64 |
| Balanced-stride-injective (оба) | 64 | **48** | **48** | 64 |

Role injectivity устраняет same-role hash aliases, но не обязана обеспечить product sum coverage. Stride-injective здесь регулярно порождает пустые product buckets. Это объяснение **математической** потери доступной ширины p02/p12; из прежнего native результата нельзя выводить единственную причину отсутствия semantic gains.

В `joint_hash_coverage.py` реализованы следующие кандидаты:
- `random_independent` (отдельные role-injective maps для каждой native пары) и `random_shared` (единый role ID layout across p01/p02/p12 и abc context). 32 seed каждого, одинаковые stock signs каждой таблицы. Shared layout храним в той же полной форме, не заявляем уменьшения bytes.
- `uniform_independent`: явная конструкция структурного ceiling. Левый набор p24 = три cosets подгруппы step8; правый набор q24/q16 имеет ровно q/8 координат в каждом residue mod8. Все суммы bins ровно 9,6,6; abc left — permutation64, ровно16 terms/bin. Никакой FIT информации для конструкции; восемь deterministic index permutations.
- `joint_constrained`: один object/relation/context layout, согласованный на всех трёх edges и abc context; leftabc permutation64. Одна замена координаты на неиспользованный hash за ход, строгая роль-инъективность. Детерминированный bounded search 12 restart variants ×1024 шагов, lexicographic минимум (max deficits, sum deficits, max occupancy CV², sum CV²). Первые/чередующиеся structured start используют cosets, остальные random. По завершении кандидат допускается лишь при coverage64 на ВСЕХ edges. Без source/sign/target feedback в структурной оптимизации.

FIT-only выбор каждого ансамбля — best average unit page Gram+joint Gram по отдельным actual FIT owners12149 и13411, без lexical labels, результата native performance или HELD. Второй winner в каждом ансамбле чисто структурный, независимо от FIT. Random, uniform и joint candidates при применении получают исходные owner-specific **stock signs**; program topology, phase permutations, page dimensions, signs/bytes и dense backend одинаковы. Ни один hash не подменяет ранее обученную нативную модель.

## Структурный результат

| Ensemble | Full-coverage candidates | Best max occupancy CV² | Colliding product-coordinate pairs (4 stages sum) |
|---|---:|---:|---:|
| Random-independent | 31/32 | .070312 | 12161 |
| Random-shared | 31/32 | .071181 | 12173 |
| Uniform-independent | 8/8 | **0** | **11904** |
| Joint constrained shared | 12/12 | .013889 | 11959 |

All winners coverage64/64/64/64. Exact independent uniform collision minimum =64×[C(9,2)+2C(6,2)+C(16,2)] =11904. Joint practically приближается к нему, не требует per-edge независимой роли; но структурная победа уже не новая ёмкость, потому что random-injective почти всегда обеспечивает full coverage. FIT objective (mean unit page+joint Gram) на fit: random independent structural .42879, random-independent FIT .41356; random-shared structural .42009/FIT .41491; uniform-independent .41939/.40463; joint-constrained .41409/**.40280**. По FIT последняя модель выглядит лучше, но это не HELD результат.

## Detached actual archived input proof

Источник actual C h: FIT12149 +13411, HELD12157,13417,13843,13853 (все независимы от FIT owner). Для13843/13853 точные archived observed h, sha подтверждён в предыдущей provenance qualification (clock unchanged). Не делалось native core/колебаний clocks/ticks. Есть реальные observed galleries 21+44+18+18=101 frames; отдельно новые deterministic recombinations этих фактических role factors 48+48+48+36=180 exact-distinct outer items. Recombination — инженерный detached possession probe, не реальные новые native observations. Каждый owner предоставляет observed и novel panel, суммарно 8 panel per method; не выдаём 281 frame use за независимые owners.

Actual hybrid programs: stock Phase permutes/rotates role vectors, p01/p02/p12 выполняют dense TensorSketch и Bridge Phase, abc выполняет TensorSketch от p01 после Bridge Phase и transformed context. Для сравнения Gram этого exact sketch вычислен независимым явным product scatter, **полная тройная explicit outer** используется как reference (не outer уже сжатого p01). Дополнительно abc stage-only reference проверяет последний bind отдельно. Kernel-facing unit-normalized page Gram отражает actual width permutation/unit feature (ортогональная permutation не меняет Gram); raw Gram и stage/chain conditional SVD отдельно. Нет learning, decoder, EOS и semantic target.

11 candidates ×128 actual hybrid program evaluations (4 source frames per panel ×4 pages) против независимого explicit scatter → **1408/1408 mathematical parity**, maximum abs difference 5.56e−17. IEEE accumulation order отличается; 0/1408 bitwise, это математический контроль, не разрешение backend substitution в native parity. Actual native dense numerical ledger у каждой руки одинаковый: 655360 products, 8192 source hash/sign terms, 7168 phase channels, 10080 fold additions на128 program checks. 1872B fixed hashes плюс одна и та же неизменённая фазовая часть. Никаких timing claims, новой training, hot rehash, GPU.

## Независимый геометрический результат (меньше лучше)

| Method | Mean unit page Gram error | Joint unit Gram error | Combined FIT-style objective |
|---|---:|---:|---:|
| Stock | .4589 | .3138 | .4299 |
| Native fixed random-injective | .4093 | .2782 | .3830 |
| Native fixed balanced-stride | .4385 | .3015 | .4111 |
| Random-independent structural | .4102 | .2793 | .3841 |
| Random-independent FIT | .4097 | .2848 | .3847 |
| Random-shared structural | .4021 | .2734 | .3764 |
| Random-shared FIT | .4101 | .2771 | .3835 |
| Uniform-independent structural | .4081 | .2817 | .3828 |
| Uniform-independent FIT | .4051 | .2790 | .3799 |
| Joint-constrained structural | **.3975** | **.2697** | **.3720** |
| Joint-constrained FIT | .4143 | .2832 | .3880 |

Structural joint winner даёт небольшой descriptive aggregate gain, но **не robust** относительно сильного random shared. Per owner combined objective:

| owner | Native random | Random-shared structural | Joint structural | Joint FIT |
|---|---:|---:|---:|---:|
|12157|.3559|.3847|.3615|.3835|
|13417|.4798|.4871|.4745|.4854|
|13843|.3618|**.3344**|.3531|.3463|
|13853|.3348|.2993|.2988|.3369|

Joint structural проигрывает native random на12157, сильному shared random на13843; на13853 разница с shared random практически нулевая. FIT-selected joint с лучшей FIT objective даже хуже random-injective в среднем. Более ровная независимая uniform occupancy (нулевой CV²) также не доминирует. ABC raw triple Gram error: native random .5944, random-shared FIT .5663, joint structural .5912, joint FIT .5984; все показывают существенную потерю относительно настоящего full triple outer. Coverage не равна выразительному содержанию.

### Known-factor conditional geometry

384 pair p01/p02/p12 panels, 128 abc (vary left/right factor) и 192 full-chain panels (fix other two role values, vary one). SVD только linear geometry до unit normalization, относительная Gram к explicit outer known-factor norm; inverse/solver не запускался. Ненулевые фиксированные факторы из фактических archived h/controlled novel panels. Пробы повторяются по owners, не независимые subjects.

| Method | Pair rank deficiency /384 | ABC /128 | Chain /192 | Pair condition p95 | ABC condition p95 | Chain condition p95 |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 352 |128|192|2.41*|—|—|
| Native random-injective |0|0|0|3.70|74.37|6.20|
| Native stride-injective |0|0|0|5.53|55.78|11.14|
| Random-independent structural |0|0|0|3.40|75.38|**5.30**|
| Random-shared structural |0|0|0|3.42|**53.63**|6.12|
| Uniform-independent structural |0|0|0|3.96|**242.97**|6.83|
| Joint-constrained structural |0|0|0|3.71|74.41|6.36|
| Joint-constrained FIT |0|0|0|3.43|74.43|6.48|

\* Stock finite-condition summaries exclude rank-deficient cases; нельзя считать условность лучше из-за отсутствующих singular values. Все 10 injective variants full rank во всех 704 panels в этой панели. ABC 64-input convolution остается ill-conditioned даже при полном покрытии; uniform product multiplicities не решает signed/fixed-factor Fourier cancellation. Joint near-uniform CV² не улучшил эту границу в сравнении с random. Parent prior adversarial proof rank15/16 остаётся: full coverage/role injectivity не гарантирует универсальную обратимость.

**Вывод по заданному вопросу:** deterministic joint full-coverage layout существует и измеримо снижает variance product occupancy, но random-injective уже saturates min coverage (31/32 each ensemble); дорогой структурный поиск не даёт устойчивого дополнительного преимущества по condition, actual archived Gram, тем более не даёт semantic evidence. Для native нового поколения рекомендовать только роль-инъективность + дешёвый structural check `all pair coverage==64`/bounded rejection при генерации layout. Проверка не требует actual FIT labels и не добавляет read-time вычислений. Не переносить joint-optimizer и не повторять native experiment только из-за улучшенного структурного score.

Артефакты: `joint_hash_coverage.py`, `test_joint_hash_coverage.py` (4 tests PASS), `benchmark_joint_hash_coverage.py`, raw XZ/summary pieces, `joint_hash_coverage_archived_sign_proof.json`, SHA index. Full monolith summary остаётся local; per-owner ≤600KiB и canonical logical reassembly verified. Raw receipts include exact layout arrays, all structural and FIT-only candidate options, archived source SHA, source h, independent held Gram/conditional metrics and dense program parity. **0 новых нативных тиков**, no GPU/core edits.
