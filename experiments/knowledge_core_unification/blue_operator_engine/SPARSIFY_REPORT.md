# BLUE — сертифицируемая временная разреженность плотных C-полей

Базис: Blue 6bac45c/HMT14, независимая разработка signed TensorSketch в этом пакете. Это **detached** оператор над реальными native SDR → HMT → C QR/Walsh координатами; не новый механизм нативной пластичности и не измерение физического тика.

## Контракт

Гипотеза: если C гипервекторы по факту плотные, но большая часть их энергии находится в небольших подмножествах, можно временно вычислять TensorSketch по наиболее значимым координатам, **не изменяя h**. Не считать приближённую операцию эквивалентной точному TensorSketch. Сохранять original h, exact fallback и оценку потерянной энергии; ни renorm, ни rewrite.

Для x' = P_I x, y' = P_J y маски проецируют на координатные ортогональные подпространства. Остаток полного внешнего тензора

E = x⊗y − x'⊗y' = (x−x')⊗y + x'⊗(y−y'),

причём две компоненты имеют непересекающиеся поддержки. Поэтому

||E||² = ||x−x'||² ||y||² + ||x'||² ||y−y'||².

Signed hashing S имеет в каждом столбце ровно один ненулевой элемент ±1. S Sᵀ диагональна, k-й диагональный элемент — число исходных парных координат, попавших в bucket k. Следовательно, ||S(E)||₂ ≤ √(max occupancy) ||E||₂. Это консервативная верхняя оценка для любых амплитуд и знаков данного фиксированного hash; реальная ошибка обычно существенно меньше. Occupancy вычисляется один раз при регистрации operator. Не является оценкой статистической ошибки TensorSketch относительно полного ядра; здесь сертифицируется дополнительная ошибка именно **sparsification относительно точного sketched output**.

Детерминированный top-k выбирает minimum kₓ·kᵧ при достаточном сохранении энергии обеих ролей. Предварительный budget ограничивает outer residual и sketch bound относительно нормы полного внешнего тензора. После вычисления приближённого результата A проверяется также относительная ошибка к неизвестному полному скетчу через нижнюю оценку ||S(x⊗y)|| ≥ ||A||−bound. Если эта оценка неположительна или bound/(||A||−bound) превышает допустимую неопределённость, применяется exact fallback. Если внешняя uncertainty >0.25, fallback происходит до выбора support. Минимальная экономия входных пар —15%. FP сравнения проверены численно с допуском 1e−12; аналитическая оценка относится к математическому оператору, а не произвольной арифметике float экстремального диапазона. Guard finite/nonfinite и underflow; zero input — exact.

Strict predeclared outer and sketch budget = .10. Отдельные exploratory .05/.20, fixed75% support и event instead of direct ablation. Новая геометрия не требует дополнительного persistent представления знаний. Отдельные маски временные, bytes-backed immutable. Число products в receipt отличает предложенные и действительно использованные support; отказавшийся sparse attempt не скрыт.

## Эксперимент

6 новых seed actual Flat owner: FIT 13309/13313/13327, HELD 13331/13337/13339. 768 native canonical SDR IDs unique/disjoint между owner и всеми 12 owner двух предыдущих TensorSketch source studies. Из каждой 128-ID bank использовано 48 ID в 3 ролевых пулах; 32 известных пары с покрытием всех 16 участников каждой роли, затем16 новых комбинаций тех же участников; третья роль в каждом C-frame независимо варьируется. Это проверка новой геометрической комбинации, **не обучение неизвестного факта**.

2 C геометрии, 3 пары полей, D32/64/256/512, шум к обоим факторам 0/.15/.40 в единицах их норм. Внешняя uncertainty передана как .05/.15/.20 соответственно, включая сильный шум при ещё низкой uncertainty. Отдельный вход uncertainty=.8 контролирует предохранитель. Exact dictionary для nearest cleanup строится из того же математического оператора на всех 48 парах, не из обучившегося Mesh/CA3. Для novel также проверяется только согласие top1 относительно known subset32, у неё нет правильной метки в этом subset.

20 736 strict case, 20 736/20 736 сертификатов соблюдены, source h и perturbed input hashes не менялись. 5/5 unittest, в том числе разная ширина, signed cancellation, zero/невалидный вход, immutable masks, точная формула остатка на случайных и специально малых координатах. Физических тактов **0**.

## HELD результат

10 368 case, принято3 120 (30.09%), отказано4 630 insufficient pair savings и2 618 relative sketch budget. Ни одного нарушения strict: actual relative error среди принятых ≤.04956, верхняя сертифицированная оценка ≤.099997.

| D | accepted/2592 | max occupancy range | max actual relative sketch error | max relative outer residual | average pair savings accepted |
|---:|---:|---:|---:|---:|---:|
|32|392|17–38|0.02486|0.02398|18.85%|
|64|695|10–16|0.03333|0.03128|19.50%|
|256|1011|5–7|0.04606|0.04452|21.56%|
|512|1022|4–7|0.04956|0.04997|22.59%|

Если смотреть только выбранные результаты, входные продукты 4 350 565 vs 4 644 864 (−6.34%); при принятых отдельно 1 100 005 vs1 394 304 (−21.11%). Но 916 400 дополнительно обработанных входных пар в отвергнутых partial attempts — нужны для честной оценки. **Общая концептуальная burden =5 266 965 vs4 644 864 (+13.39%)**. Это сравнение input-active pair counts с direct scatter, не аппаратный MAC измеритель; actual backend products отдельно в receipts, exact dense backend имеет D² products, event — CountSketch support-product count.

| D | timed HELD | adaptive direct candidate median µs | adaptive event candidate | exact dense | exact direct | exact cached*
|---:|---:|---:|---:|---:|---:|---:|
|32|648|58.117|58.102|10.375|13.576|7.831|
|64|648|59.329|59.394|10.892|13.510|7.812|
|256|648|65.928|69.719|16.876|13.580|8.062|
|512|648|66.880|71.762|29.734|13.750|8.202|

*Cached baseline дополнительная static pair-index таблица +3072/+4608 bytes, не matched storage. Кандидат измерен со всей логикой выбора, построением масок, receipt и exact fallback; exact baselines возвращают готовый frozen vector без diagnostic receipt. Random interleave 7 измерений, 2 warmup; тайминг каждый 4-й case независимо от результата. Нет latency-выигрыша ни при32/64, ни при256/512 даже при сравнении с no-cache exact. Поскольку сами компактные точные pair operations очень дешёвы, выбор топ-k и повторный exact путь дороже сэкономленных произведений.

## Геометрические эффекты и контроли

| noise | held strict accepted | exact cleanup /3456 | approx cleanup /3456 | exact/approx top1 agreement |
|---:|---:|---:|---:|---:|
|0|1105|3456|3456|3456/3456|
|.15|1019|3456|3456|3456/3456|
|.40|996|3453|3453|3456/3456|

81 216 попарных сравнений clean exact/approx: high cosine >.99 —0/0, max Gram difference .032483, mean per-panel RMSE .002307. На 3 456 novel queries top1 в known-only bank согласуется3433/3456, поэтому не утверждать полностью неизменную геометрию: 23 переупорядочивания даже при сохранении near cleanup в полном exact dictionary. Все источники сохранены без модификации.

Clean-only exploratory (3456 cases/variant):
- .05: accepted509, actual relative max .02462, 3 456/3 456 certified.
- .20: accepted647, actual relative max .08578, 3 456/3 456 certified. **Более слабый общий budget приводит к меньшему acceptance, чем strict .10 (1105)**, потому что planner выбирает наиболее сильную разрешённую truncation, затем второй относительный guard чаще её отбрасывает. Это недостаток политики one-shot, а не математической оценки.
- fixed75: accepted1, остальные3455 отклонены outer/sketch pre-budget.
- event candidate: те же1105 принятых, max direct/event output diff8.33e−17; нет выигрыша в latency.
- external uncertainty=.8: 3 456/3 456 exact fallback до попытки, zero attempted pairs.

## Решение

**Не включать автоматическую sparsification плотных C в штатный CPU путь Blue.** Защита математически работает и сохраняет h, однако на реальных плотных C координатах затраты на доказательство и fallback перекрывают выигрыш. Для backend использовать прежний независимый вывод: exact dense32/64, direct256/512; optional static cached table при явном бюджете. Разреженность лучше использовать при выборе ZAP страниц/операторов или действительно нулевых физических событиях, не навязывать её плотным h.

Перспективная отдельная гипотеза — калиброванный safety headroom на FIT (меньше предельно допустимой truncation, реже rejected attempts), либо безопасное переиспользование support плана в одном запросе через несколько мостов при строгой проверке input pin и конфигурации hash. Это потребует нового independent test; не обещается ускорение. Полезно, что данный результат отделяет доказуемую ошибку sparsification, статистическую ошибку скетча и нативное обучение.

## Reproduction / evidence

Из checkout:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_tensor_sparsify
    python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_tensor_sparsify --assets ../blue17_assets

sparsify_evidence_index.json содержит SHA-256 и размеры шести lossless owner-specific compressed receipt. Файлы sparsify_evidence_<seed>.json.xz содержат все case, source/frame/input/output hashes, masks, support/error bounds, fallback reasons, actual products, per-case raw timing и nearest outcomes. Разбиение проверено exact reassembly. Первая попытка сохранения monolithic JSON завершилась после вычислений с ошибкой numpy int64 serialization; исправлен scalar conversion, полный независимый rerun завершён, только завершённый receipt считается evidence.
