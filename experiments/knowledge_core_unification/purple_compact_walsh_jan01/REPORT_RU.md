# PURPLE P9 — неявная Walsh-геометрия и компактная факторизация HKB

**Детачированный исследовательский read-only адаптер к существующему
sole-M CompactGate (P8).** Не изменяет source authority, CodecPolicy,
текущие M pages, существующие runtime, shared TYPES или defaults.
Действительность чтения/предложения определяется точным текущим
CompactIssued; никаких новых полномочий или обучаемого ответа.

## Механизм

P8 устранил raw M + compact duplication, но основные затраты
геометрии остались в больших матрицах A и dual. В исходной HKB
знаки адресной привязки задаются seed/key, а базис — Walsh-Hadamard.
Значит, полная плотная матрица не нужна в постоянном кэше.

1. Неявные прямое и обратное умножения через нормированные
   батчевые FWHT, по каждому slot только deterministic sign bits и
   индексы нужных Walsh columns. Hybrid исключает первые n anchor
   coordinates и сохраняет их исходные точные 6-bit ordinal.
   Bound использует все координаты; ordinal отдельно проверяется
   существующим strict snap/source gate. При одинаковой геометрии
   сохранены прежние математические коэффициенты.

2. Exact integer Gram из cross-slot sign products. Для пары адресов
   вычисляем целочисленный спектр FWHT от произведения знаков, с
   нулевой маской префикса hybrid. Gram block извлекается по XOR
   Walsh column indices; суммы в диапазоне ±512 точно представимы
   int16. Никаких source values или learned truth в Gram.
   Бounded pair spectrum cache keyed width/seed/exact address pair.
   При изменении anchor cut на ≤4 строки обновляем спектр точным
   целочисленным добавлением/вычитанием signed Walsh rows, а не
   approximate rank update. Большое изменение пересчитывает FWHT.

3. Известная simplex constraint позволяет уменьшить q: 3n → 2n
   для hybrid relations и 4n → 3n для bound weights+ordinal.
   Ортонормированная tangent projection исходного треугольника,
   фиксированный центр, точный projected Gram, консервативная
   eigenvalue/condition граница и Cholesky residual certificate.
   Храним только packed lower triangular factor, geometry center,
   адресные sign bits и индексы. Никакой retained dense A или dual.
   При изменении структурного signature фактор строится заново;
   неподтверждённое Woodbury/Cholesky rank-update не применяется.

4. Portable NumPy blocked triangular solve с блоками ≤16×16, без
   нового полного solve; необязательный SciPy triangular backend
   загружается лениво. Оба математически проверены. Все факторы
   immutable bytes с exact layout/seal; source pins/значения не
   хранятся. Плотная исходная M геометрия может оставаться временно
   в точном bootstrap/acquisition P8; здесь меняется только read
   factor, не утверждается ускорение cold source admission.

5. Каждый геометрический результат проходит исходную residual
   tolerance 1e-8, strict mask/ordinal, полный актуальный factual
   source gate и current generation. Reference parity independently
   tested (same M ≤1e-8), optional offline audit тоже work-capped.
   Если фактор или residual не квалифицированы, только прежний
   точный decoder может быть fallback, **если** его известный
   workspace укладывается в cap; иначе строгий отказ. В timed/read
   panel fallback не потребовался. Семантические предложения
   сохраняют общий request SHA, epoch, M generation и directory
   seal точно для того же sole CompactIssued.

6. Cache cap — точная модель retained factor/pair bytes
   (плюс metadata allowance), workspace cap — консервативная модель
   известных NumPy/C-array allocations, не OS-level RSS limit.
   Реальный RSS/heap отдельно измерен. Rank-cost-aware policy
   (GreedyDual-size-frequency ablation) использует только размер
   фактора, structural factor-build work и уже наблюдённые cache
   hits; никакой source/query answer информации. LRU остаётся
   основной контроль.

## Exact numeric differential, отдельные свежие layouts

Сиды 21951/21953/21959; 256D нагрузки 6/12/15 identities,
512D 6/12/24/30 identities (4 facets на identity).
42 geometry/layout попытки: **12 отказов исходной FP64 геометрии**
(исходный codec не допущен, не пытаемся выдавать из них знание),
30 qualified layouts. 210 codec attempts, 120 source-admitted,
90 codec refusals.

Все **120/120** для каждого из affine NumPy, full NumPy, affine SciPy:
точный mask/ordinal, source fields и reference parity, 0 fallback,
0 parity refusal. Exact integer Gram против исходного dense AᵀA:
max error 5.773e-15 (floating normalization только); forward/adjoint
также ≤1e-11, абсолютная фактическая ошибка много меньше.
Affine max same-M reference error 4.000e-9, source error 2.341e-9;
full NumPy 1.019e-14 reference error, source error 5.651e-9.
Affine projection корректирует небольшую исходную численную simplex
погрешность, но не заявляется биологическое обучение или новое знание.

Строгий 2MiB workspace в отдельной проверке: **72 восстановлений,
48 отказов** из 120 исходно квалифицированных codec pages,
ни одной некорректной выдачи. Reference audit выполняется отдельно
и не проталкивается внутрь строгого work cap.

## Fresh sole-M held worlds, одинаковые retained cache ceilings

Сиды 21921 (48 mixed), 21931 (72 skew sparse), 21939 (24 dense,
маски 8–64 facets). Оригинальный sole Context-small CompactGate
(1MiB planner,128KiB decisions) одинаковый во всех compact arms;
strong packed flat sole-M построен на независимом владельце с
точно тем же source journal/root/epoch. Шесть фаз: initial,
revision, mask growth, revoke, single witness (M unchanged),
квалификация второго witness. 1/4/16 random/local batches,
одинаковый query schedule, 32MiB modeled workspace для Walsh,
2MiB и 256KiB отдельные равные retained geometry cache ceilings.
Explicit no-pair, full-vs-affine, optional SciPy-vs-portable ablations.

**Каждый из десяти режимов: 876/876 положительных +42/42
отрицательных full audit, 4,536/4,536 scheduled requests, 171/171
proposal проверок**. Proposal status: 105 ambiguous, 48 candidate-only,
18 unknown, точные source proof/pins/coverage/support и выбор.
Все same-M Walsh outputs ≤5.670e-9 reference error, zero fallback.
Отдельный packed-flat codec независимо проверен в source TOL 1e-8;
между двумя самостоятельно qualified source codecs максимальный
разрыв 1.006e-8 (теоретически ≤2e-8), точный ordinal/mask сохранён.
Не ослабляли строгий same-M parity ради сравнения и не прячем это
различие двух отдельно квантованных codec.

Median 16-query random/local latency, ms:

| Режим | 48 mixed | 72 sparse | 24 dense |
|---|---:|---:|---:|
| Exact SVD no cache | 32.15 / 19.75 | 12.66 / 7.39 | 71.06 / 65.90 |
| Dense dual 2MiB | 39.07 / 20.24 | 7.39 / 4.76 | 110.74 / 107.43 |
| Dense dual 256KiB | 46.55 / 25.96 | 15.89 / 8.41 | 121.01 / 107.34 |
| Walsh affine SciPy 2MiB | 15.01 / 9.46 | 9.80 / 6.19 | 17.21 / 17.36 |
| Walsh affine NumPy 2MiB | 14.38 / 9.17 | 10.77 / 6.59 | 18.13 / 19.24 |
| Walsh full 2MiB | 13.16 / 8.78 | 10.28 / 6.61 | 30.03 / 36.02 |
| Walsh affine no-pair 2MiB | 13.07 / 8.70 | 11.49 / 6.27 | 18.97 / 19.37 |
| Walsh affine NumPy 256KiB | 27.17 / 14.02 | 9.95 / 6.42 | 33.17 / 35.53 |
| Packed flat | **7.33 / 8.16** | **5.75 / 6.05** | **11.26 / 14.84** |

Portable implicit 2MiB vs dense dual 2MiB: mixed random batch
~2.72x быстрее, dense ~6.11x. Sparse old dual с полностью горячим
кэшем быстрее Walsh. При tiny 256KiB implicit существенно выигрывает
у dense dual (dense random 33.17 vs121.01ms). Packed-flat остаётся
быстрее в random workload всех миров; отдельный sparse local median
dense dual 4.76ms лучше flat6.05ms, но не универсальный результат.
Никакой forced superiority над flat. Все времена shared CPU,
single BLAS thread, medians, не абсолютная гарантия.

### Фактический cache pressure и churn

2MiB ceilings одинаковы, фактическое заполнение закономерно
различно. Mixed dense dual 464 misses /284 hits, 1,975,072B;
Walsh NumPy 11 misses /737 hits, 506,710B. Sparse dense dual
15 misses/838 hits, 1,995,376B; Walsh 15/838, 232,482B.
Dense dual 1049 misses/25 hits, 1,127,584B; Walsh affine 15/1059,
1,139,124B. Полный Walsh без simplex tangent на dense: 338 misses
и 1,766,377B, существенно хуже affine. Сам факт полной source
выдачи и одинаковые queries не менялись.

Across held worlds affine 2MiB строит 41 фактор, 2634 hits;
full 364 factor builds/2311 hits. Exact pair cut reuse 77 updates
vs 501 full spectra; no-pair 578 full spectra. Portable pair full
FWHT средний ~40.74µs, exact delta ~10.10µs. Экономия pair-cache
блоков реальна, но частичный cache split иногда проигрывает
большему factor-only: no-pair mixed быстрее, особенно при 256KiB.
Не продвигать pair cache без workload-specific memory tradeoff.

Peak accepted known-array work 5,763,072B affine, 8,712,192B full,
при cap32MiB. Strict 512KiB threshold на positive corpus:
**444 восстановлений/432 отказа**, sparse436/436, mixed1/292,
dense7/148. Полные источники/выходы для принятого verified,
отказ никогда не становится ответом.

## Реальная память всего sole gate (fresh process per arm)

Source owner + exact Gate + единственный M + planner + warmed
read factor cache. Дедуплицированный reachable instance/container
heap, NumPy/base storage и immutable bytes; module globals/
функции/BLAS external allocations исключены из модели, зато
Linux RSS и high-water измерены независимо. Все sole-M arms имеют
0 raw M/pages. Lazy SciPy используется только в её arms, поэтому
её реальная библиотечная память не скрыта в flat или NumPy baseline.
В mixed source wire compact одинаковый 140,735B, flat139,214B;
в dense одинаковый внутри compact family. Нет изменения M wire:
это алгоритм геометрического вычисления.

| Regime / cache | Warm heap B | Warm RSS KiB | Actual factor+pair B | Refresh traced peak B |
|---|---:|---:|---:|---:|
| mixed dual 2MiB | 4,182,953 | 52,828 | 1,955,312 | 8,659,288 |
| mixed Walsh NumPy 2MiB | 2,723,503 | 50,784 | 435,482 | 6,137,447 |
| mixed Walsh NumPy 256KiB | 2,502,767 | 50,904 | 232,890 | 5,920,525 |
| mixed Walsh SciPy 2MiB | 2,723,507 | 82,592 | 435,482 | 18,333,732 |
| mixed packed flat | 1,123,725 | 43,080 | 0 | 2,693,616 |
| dense dual 2MiB | 2,072,696 | 49,352 | 479,312 | 12,882,363 |
| dense Walsh NumPy 2MiB | 2,701,962 | 50,396 | 1,082,300 | 6,287,305 |
| dense Walsh NumPy 256KiB | 1,847,823 | 51,012 | 233,837 | 6,519,450 |
| dense Walsh SciPy 2MiB | 2,701,966 | 83,044 | 1,082,300 | 18,484,203 |
| dense packed flat | 1,014,698 | 43,124 | 0 | 2,820,201 |

Mixed portable: ~34.9% lower heap, ~3.9% lower warm RSS and
~29.1% lower traced refresh peak vs dense dual. Dense portable:
retains all useful factors unlike old severely thrashing dual,
поэтому live heap выше (+30%), RSS близок (+2.1%), зато
traced refresh peak меньше ~51%. Absolute peak RSS and all source
costs in raw data. SciPy optional import adds ~30MiB actual RSS
after warming despite equal modeled cache bytes; don't recommend
it as low-RAM production default. Portable NumPy path does not
import SciPy at all (verified fresh process). It is slightly slower
than SciPy in dense but far better in RAM. Strong flat remains
lowest full retained memory.

## Rank-cost eviction, equal tiny cap

Independent seeds21981 48 mixed /21983 24 dense,
72 batches per phase (1/4/16, 70% two hot contexts, 30% whole
known address set), initial/mask-growth/revoke, same exact sole
gate and query schedule. Each arm 2,985/2,985 positive +39/39
negative requests; source AND same-M reference parity.

| 256KiB cache | Mixed median16 / misses | Dense median16 / misses |
|---|---:|---:|
| Dense LRU | 29.90ms /574 | 114.26ms /786 |
| Walsh affine LRU | 13.93ms /245 | 34.95ms /726 |
| Walsh rank-cost | 13.20ms /209 | 31.64ms /732 |
| Walsh no-pair LRU | 11.55ms /104 | 33.09ms /692 |

Rank policy can reduce mixed misses by ~14.7%, but dense misses
increase and no-pair often outperforms both. No evidence of universal
rank eviction superiority. Preserve as optional experiment, prefer
simpler no-pair when factors fit and structural recompute is infrequent.

## Reproducibility and boundaries

81 tests before rank ablation, **82/82** final focused+existing sole M,
source complete/inventory/rollback and P6/P7 controls.
New tests: exact Gram/forward/adjoint, integer prefix updates both
directions, bounded workspace refusal, cache integrity, source field
and proposal parity, stale epoch, source-only revisions reuse exact
layout; mask growth invalidates old factor, portable blocked solver,
bounded rank cache parity. No source material fetched or runtime
defaults changed. Raw results (final, historical eager-SciPy, precision,
rank, per-process memory and summary) are inspectable plain JSON.

Reproduce with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 from repo root:
python -m experiments.knowledge_core_unification.purple_compact_walsh_jan01.benchmark;
python -m ...purple_compact_walsh_jan01.precision_panel;
python -m ...purple_compact_walsh_jan01.memory_probe MODE mixed|dense;
python -m ...purple_compact_walsh_jan01.rank_cache;
python -m ...purple_compact_walsh_jan01.collect;
unit module test_walsh. SciPy optional only for its experimental
comparison; NumPy path independently works without it.

**Disposition:** implicit Walsh+simplex factor is a genuine
geometry-side efficiency mechanism for dense/mixed pages under
bounded retained cache, not a proof of universal better storage/
address read than packed flat. Keep sole Gate and original source
admission/epoch/ordinal unchanged. Prefer portable NumPy and
workload-aware factor budget; small sparse pages may still use the
old dual or direct exact solving. Keep as detached research;
no runtime activation, GPU, native Ziwago response or full CI claim.
