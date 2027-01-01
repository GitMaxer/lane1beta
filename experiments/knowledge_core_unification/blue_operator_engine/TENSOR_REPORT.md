# BLUE — событийный TensorSketch и локальные операторы

Базис: Blue 6bac45c, общий HMT14 1f7c2c9. Кандидат **отделён от production runtime**; ниже — вычислительная арифметика, не нативное обучение SNN. Не заменяет HKB или ZAP. Режимы не принимают целевой ответ.

Источники: Pham & Pagh, [Tensor Sketch, arXiv:2505.08146v2 §4](https://arxiv.org/html/2505.08146v2), раздел о свёртке CountSketch; Renner et al., [Sparse Vector Binding on Spiking Neuromorphic Hardware Using Synaptic Delays, ICONS 2022](https://www.sandamirskaya.eu/resources/ICONS_2022_Renner_VSA_Loihi_binding.pdf), локальная циклическая свёртка блочных кодов. Второй источник использует задержки и детекцию совпадений на Loihi; здесь только CPU-оператор с событийным списком, никаких Loihi-замеров.

## 1. Контракт и математическая граница

Для независимых ролевых знаков s,t и хешей H,G:

S(x,y)[k] = Σ_(i,j : Hᵢ+Gⱼ ≡ k mod D) sᵢtⱼ xᵢyⱼ = (CS_H,s(x) *_D CS_G,t(y))[k].

* event: суммирование только ненулевых CountSketch корзин. Для ≤1024 пар — bounded sparse gather/bincount, выше — цикл по меньшему support. Не FFT и не материализация плотного внешнего произведения. Ноль после signed cancellation не участвует в дальнейшей свёртке.
* dense: прямая свёртка с folding, без FFT; FFT — контрольное вычисление того же результата, outer — независимый явно материализованный oracle.
* Ролевые хеши независимы, поэтому перестановка **значений между ролями** не равна перестановке порядка вычисления свёрток. Коллизии скетча неизбежны: внешний тензор больше D, точной обратимости нет. Вектор роли остаётся отдельным исходным состоянием.
* BlockCircular — точная отдельная циклическая свёртка по размерам роли. Известный signed one-hot множитель обратим сдвигом и знаком. Общий множитель не всегда обратим (контрпример [1,−1] * [1,1] = [0,0]).
* StreamingTensorSketch: сохраняет составляющие и локально обновляет результат по S(Δx,y)+S(x',Δy), эквивалентно двум линейным и смешанному члену. Наличие сохранённых составляющих не означает восстановление из скетча. Атомарный finite guard, явный rebase. FP cancellation/history может накапливать ошибку; rebase при необходимости. При sparse updates не меняем хеш-таблицы.
* TensorProductSketch: независимый CountSketch каждой роли **один раз**, затем композиция свёрток. Перехеширование промежуточного скетча — другой оператор, не эквивалент. Для трёх ролей support_cost использует modulo-D bitset sumset и оценивает стоимость трёх порядков, не читая амплитуды, ответы или выходы. Это верхняя оценка поддержки при возможных signed cancellation; не гарантия оптимальности для каждого произвольного входа. Многоролевой outer ограничен 2 млн координат.

## 2. Независимые проверки

7/7 unittest, 6 seeds (fit 13103/13109/13121; held 13127/13147/13151), 318/318 парных вычислительных сценариев: event/dense/FFT/direct outer совпали при atol=rtol=1e−12, максимальная абсолютная ошибка 2.22e−16. Варианты 24×24→32, 24×16→64, 64×64→256/512, 256×256→512/1024, нулевой вход и возрастающая sparsity. В unit tests также нечётная ширина, ширина 1 и signed cancellations. 480/480 локальных испытаний: изменение первого блока не меняет байты остальных блоков; event vs FFT max 5.55e−16. Никаких нативных физических тактов в этом пакете.

На 3 held seeds, 144 известных случайных пар на seed, noisy perturbation L2=.4 к каждому фактору, nearest cleanup по нормированному скетчу. Для 24×16:

| D | RMSE приближения exact tensor kernel | correct cleanup |
|---:|---:|---:|
|32|0.1772|432/432|
|64|0.1222|432/432|
|128|0.0898|432/432|
|256|0.0611|432/432|
|512|0.0429|432/432|

Exact factorized outer kernel 432/432, так что улучшения самого знания над контролем **нет**. Для 24×24 и 64×64 при D32 — 431/432, exact432; при D≥64 — 432/432. Между 144 известными случайными парами в каждой панели high cosine >.99 нет; это не доказывает отсутствие хеш-коллизий в иных режимах. Перестановка ролей на 24×24 даёт малый средний cosine .015–.046 в измеренных seed/width. Cleanup использует известный словарь, не проверяет неизвестный факт.

## 3. Реальная CPU стоимость

End-to-end microbenchmark вызова bind включает проверку, выделения, receipt, frozen output; 41 interleaved измерение на grid, 5 warmup исключены. Latency — median по каждому отдельному grid, сумма ниже сравнивает набор grid (не отдельное измерение смешанной нагрузки и не нативный tick). NumPy 2.3.5, 1 thread caps, параллельная нагрузка общей машины возможна.

| D | held grids | event fastest | dense fastest | FFT fastest | Σ median event µs | dense | FFT | fit event/dense switching* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|32|21|3|18|0|338.8|275.47|398.46|273.49|
|64|18|3|15|0|289.11|248.13|347.51|242.05|
|256|27|16|11|0|846.25|581.24|592.34|486.85|
|512|60|48|0|12|4639.57|2424.37|1522.30|1371.92|
|1024|33|24|0|9|4157.70|3571.79|1016.98|1229.49|

*threshold fit только по отдельным seed, событие при nnz(CSx)·nnz(CSy)≤ threshold; thresholds 0,0,64,992,1024 соответственно; сумма медиан выбранных уже измеренных backend, не дополнительное измерение авто. Auto принимает threshold явно. Универсального crossover нет: на компактном D32/64 dense выигрывает все ненулевые grids, хотя event использует существенно меньше математических products. На D1024 допускаемый FFT всё ещё выигрывает у двухрежимного no-FFT switch по суммарному времени. Порог надо калибровать на конкретной платформе и измерять native tick.

Мат. products: event = nnz(CSx)·nnz(CSy), dense = D², outer = p·q; hashing = nnz(x)+nnz(y); fold add = D−1; FFT complex bins учитываются отдельно (не выдаются за MAC). Это алгоритмическая, **не аппаратная** инструкция/энергия. BindingReceipt содержит scratch lower bounds; не peak RSS и не включает все transient allocator buffers. Signed table storage 9(p+q) bytes, output 8D bytes float64, для 24×16→64: 360+512 bytes; точный раздельный внешний тензор 3072 bytes. При event gather bounded pairs ≤1024 требуется дополнительно минимум 16 bytes/pair для индекса/произведения.

1,152 последовательных sparse delta updates: 23,680 против 317,184 products полного event пересчёта (−92.53%), max Δ6.11e−16, state 1856 bytes + hash tables 360 bytes. **Реальный CPU median delta20.561µs vs fresh18.217µs: экономия products не означает latency-выигрыш.** V1/V2 промежуточные сохранённые receipts отражают прежние row-loop и более раннюю full three-term delta реализацию; замена на bounded vectorized gather и слитый delta улучшила сам алгоритм, но не изменила вывод о latency compact. Финальный код воспроизводит только финальный receipt; предварительные архивы — историческая диагностика (не отдельные независимые подтверждения).

## 4. Композиции трёх ролей

6 независимых seeds (13127/47/51/59/63/71), 1152 пробы (24+24+16 входов; D32/64/256/512; неравномерный support). 6912 вычислительных порядков; event и FFT совпали с явно захешированным тройным outer, max 6.66e−16/6.38e−16. Все 1152 support_cost решения совпали с oracle minimizer числа event-products, не используя сам выход. Однако sparse-first оказалось хуже обычного fixed order: 840724 > 750706 products. Support_cost: 736251 против 750706, −1.93%, оптимально для данного fixture. CPU latency stock27.80µs/sparse-first28.13µs/support-cost38.56µs — вычисление контракта стоимости само стоит ресурса. Не включать этот переключатель по умолчанию для компактных 3 ролевых блоков; проверить более широкие, сильно неравномерные и повторяющиеся потоки с кэшированием support policy.

## 5. Reproduction

Из корня checkout:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_tensor_sketch
    python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_tensor

Финальный массив individual cases и raw timing: tensor_evidence.json.xz. Предварительные отдельные версии: tensor_evidence_v1.json.xz и tensor_evidence_v2.json.xz. Параметры, split и every case в receipts. Это математико-инженерный кандидат: требуется нативная проверка C+B+ZAP с реальной тиковостью и привязкой к HKB, не интеграция по одному detached RMSE.

## 6. Аудит реально поступающих C-координат (отдельный этап)

Использован непосредственно Flat / native VSA encoder, HMT compile_native_tokens и обе действующие Blue C Geometry / WalshGeometry. 6 новых независимых Flat seed (FIT 13201/13207/13211, HELD 13217/13219/13229), 768 уникальных BPE ID: разные токены между всеми owner и split, native canonical addresses уникальны 768/768. 48 трёхролевых сочетаний/owner, 2 геометрии, 3 пары полей, 4 ширины. 6 912/6 912 вычислений event/dense/FFT/direct outer совпали; max error 1.11e−16. 3 456/3 456 HELD switch output совпали с outer. Clock before/after 0, **ноль физических тактов** — реальные исходные коды, но detached оператор.

Результат о разреженности: в каноническом SDR 40/2048 единиц на токен (1.953%); после 64D HMT 49 121/49 152 координат точно ненулевые (~99.94%), 368 ≤1e−12. Обе компактные карты QR и Walsh — **36 864/36 864** реально ненулевых координат в подсчитанных ролевых появлениях каждой геометрии. Ни одной ≤1e−12. При пороге 1e−3: только 240/36864 QR и 266/36864 Walsh. Это не оправдывает искусственную обрезку как exact. Разреженность ZAP выбора зон не равнозначна разреженности самого h.

FIT thresholds no-FFT event/dense: D32/64/256→0 (dense для ненулевого support), D512→576. Ни одной HELD строки с иной выбранной политикой внутри соответствующей ширины — на этом плотном fixture селектор фактически статичен по D. 3454/3456 совпали с самым быстрым наблюдённым из event/dense/FFT. Теперь actual auto switch тоже измерен отдельно, не только модель суммы.

| D | HELD rows | event products | dense products | explicit outer products | median event µs | dense | FFT | actual auto |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|32|864|198912|884736|387072|18.227|13.500|19.770|13.576|
|64|864|289632|3538944|387072|18.748|14.001|19.950|14.101|
|256|864|362688|56623104|387072|20.400|19.318|22.534|19.459|
|512|864|370272|226492416|387072|21.692|32.708|25.648|21.818|

На D512 математических products −99.84% vs direct **circular convolution D²**, но лишь −4.34% vs прямой внешний тензор компактных факторов. Поэтому против D² нельзя заявлять реальный выигрыш над оптимальным алгоритмом: при плотных исходных 24×16 и 24×24 малое p·q важнее огромного D. Сохранены сырые per-case тайминги и actual clock guard в tensor_native_support.json.xz. В HKB следует различать разреженную активацию **страниц/операторов** и подлинно разреженные координаты.

## 7. Сильный прямой comparator и стоимость кеша

Дополнительно реализован bind_fast: точный результат без конструирования BindingReceipt, режим direct рассыпает подписанные произведения исходных активных пар прямо по выходным корзинам, без независимых CountSketch редукций, не FFT. Он использует те же неизменяемые signed hash tables; без persistent cache. CachedPairScatter — ещё один контроль, статические хеш-адреса всех компактных пар, не сохранённые результаты/ответы; cache имеет плату +8*p*q bytes (3072 для24×16, 4608 для24×24). Его нельзя считать сопоставимым по памяти с обычным хешем 360/432 bytes. Cache ограничен по pair count при создании.

Повтор на 6 других свежих Flat owners / 768 новых токенах, строго disjoint относительно первого аудита: FIT 13231/13237/13241, HELD 13247/13249/13259. 3 456 cases (24 tuples/owner ×2 geometry ×3 пары ×4 width), 1 728 HELD. Все 5 fast backends совпадают с explicit outer, max 1.94e−16. Дополнительный unittest; суммарно 8/8. Тики0. Здесь все backend измерены **без receipt**; сравнивать строки этой таблицы между собой, а не напрямую с предыдущей.

| D | HELD cases | median event µs | dense | FFT | direct | cached (+memory) | best no-cache from FIT |
|---:|---:|---:|---:|---:|---:|---:|---|
|32|432|14.862|10.024|16.304|12.924|7.471|dense|
|64|432|15.148|10.486|16.565|12.909|7.461|dense|
|256|432|16.575|15.604|18.778|13.069|7.621|direct|
|512|432|17.831|28.758|21.723|13.240|7.781|direct|

Избранная шириной fixed политика FIT — самый быстрый no-cache backend на 1727/1728 HELD cases. Cached быстрее всех на1728/1728, но требует 3072/4608 дополнительных static bytes на каждый pair table. При жёстком memory budget **dense32/64, direct256/512**, а не event по одному только вычислению D². При действительно разреженных сигналах сохранять event и калибровать на конкретном support. Для этих реальных плотных C блоков динамический селектор backend по плотности не показал полезности над fixed policy; выбор геометрического **оператора** по наблюдённому результату — отдельная исследовательская задача. Cached может быть обоснован на часто используемых мостах по бюджету, но не заранее для всех зон.

Воспроизведение обоих аудитов из checkout (PYTHONPATH должен включать совместимый torch и корень):

    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_native_support --assets ../blue17_assets
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_native_support --assets ../blue17_assets --direct-audit

Финальные receipts: tensor_native_support.json.xz, tensor_native_direct.json.xz. Не заявляется улучшение M/Θ, обучение отношений, GPU/Loihi или native tick latency по этим detached измерениям.

### Исполнительный ledger direct

Режим receipt(mode='direct') возвращает те же значения, что bind_fast(...,'direct'), в том числе нулевой вход и signed cancellation. products = nnz(x)·nnz(y); source_sign_terms = nnz(x)+nnz(y); pair_address_terms = products; pair_index_bytes_lower_bound =8·products (int64), индекс+float64 произведение 16 bytes/pair. hash_terms — активные source hash/sign записи, а diagnostic_count_terms — отдельно подсчитанные дополнительные CountSketch terms только для метаданных left/right_sketch_nnz в receipt. Fast API этих диагностических свёрток не строит. Scratch lower bound в receipt включает две диагностические CountSketch корзины и результат (3·D·8) +16 bytes/pair, не peak RSS и не hardware instruction count. Unit parity ledger пройдена. Исторический timing receipt был получен до добавления новых полей ledger, fast API математически/алгоритмически неизменён.
