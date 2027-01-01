# SYNARCH / HMT-13 — Adaptive Source Event Rendezvous & Source-Resolved Metabolic Gate Credit

## Аудит Wave21

База: `2e04d5ceb6527e0c5e851f79f0a442dbf6de27ad`. Нативное дерево
`ziwago/`: `cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e`; пакет 255 Python-файлов
SHA256 `c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743`
(как у detached HMT12). Wave21 объединила Blue, Orange, Yellow, HMCE,
HMCE2, HKB, сохранив нативное дерево и trainer. Источник:
[Wave21](../../knowledge_core_unification/global_merge/WAVE21_REPORT_RU.md) (фактический путь:
`experiments/knowledge_core_unification/global_merge/WAVE21_REPORT_RU.md`).

| Наблюдение | Следствие |
|---|---|
| Blue W23: ATP restoration 5/5 ранее доступных single-token+EOS против 0/5 stock на одном owner; 48 уроков не восстановили EOS | Изолировать метаболическое сохранение навыка от его приобретения |
| Orange M466: 12/12 двухсегментных readback, 24/24 естественных EOS с двумя внутренними навязанными cues; прежняя свободная joint generation 0/36 | Нужна свободная композиция, не очередной teacher cue |
| Yellow Y411: 96→63 ticks, 150→98 spikes, 8/12 сокращённых окон, продолжение не квалифицировано | Событийная эффективность требует проверки сохранения поведения |
| HMCE/HMCE2: синтетический перенос 3200/3840 против 1600/3840; HMCE2 Stage13 не поднял native free speech (0/18) | Держать 64D гармонические блоки и 256/512D память, но требовать source-disjoint native evidence |
| HKB13: residual 1.11e-16, incremental parity; 0/2 Flat gate, перенос ухудшился | Не путать арифметическую консервацию и полезную геометрию |
| HMT12: 36/36 topology, 12 локальных фазовых преимуществ, median 17.9236×, 6/18 полных совпадений фаз, max target gain 2.23219e-5 < 1e-4; 0 смен winner, 0 hypotheses | Адаптировать фазу к физическому событию, разложить амплитуду, учитывать рекуррентную утечку |

[HMT Native Contracts Wave21](https://github.com/GitMaxer/lane1beta/actions/runs/53065625166):
103 tests + 103 subtests; [Tests](https://github.com/GitMaxer/lane1beta/actions/runs/53065625331)
ordinary suite 4248 passed, 74 skipped, 85 subtests. Но exact-current-source
admission job и [UKC native-components-cpu](https://github.com/GitMaxer/lane1beta/actions/runs/53065625205)
остались RED на legacy exact-runtime gates. Не переопределять pins, не
скрывать эти отказы. Синтетическое доказательство не разрешает default enable,
переобучение master или запуск GPU G3.

## Реализовано (opt-in)

* `core.py`: ASER выбирает до двух реально доставленных локальных событий
  в префиксе из восьми **уже физически выполненных** контрольных тиков.
  Для каждого ищется ближайший свободный предыдущий tick без локальной
  доставки. Оба момента должны выдержать максимальную ступень замороженной
  HMT10 лестницы с applied ATP/ADO, ACh, NE. Сравнение равнодозовое;
  target/logits не участвуют. Если подходящих событий нет, только 16 тиков
  (два независимых контроля), никаких signed probes.
* Два контроля выполняются ровно по одному разу, не подменяются друг
  другом: 2+12 отдельных физических arms вместо 24, то есть 112 вместо
  192 ticks (41.67% меньше). Это оценка работы **эксперимента**; не
  ускорение рабочего организма или обещание wall-clock uplift.
  `as_hmt12` пересобирает старую структуру без повторной физики;
  отдельный реальный legacy прогон обязан совпасть всеми arm identities
  и evidence SHA. Плановый предел остается консервативным HMT12 (192).
* `native.py`: actual Flat + exact native VSA cue, SLL, IntegratedOrganism.present
  и Mesh; CPU batch=1; прежний outer cue, одинаковый anchor, неизменные
  карта контактов и словарь; no learn, suppress credit, strict rollback.
  Собираются реальные spikes, routing, chemistry, NE gain, final-source
  tags. Native projection повторно вычисляется без дополнительного
  физического тика и сверяется с упорядоченным FP32 scatter NumPy.
* Доставленная зональная амплитуда:
  `clip(projected * router * ATP/(1+(ADO/0.35)^2) * NE_surprise * release,0,2)`.
  Проверка всех фактически доставленных зональных клеток; рекуррентные
  клетки не приписываются зоне. На положительных несатурированных
  source-matched клетках odd log-response = сумма пяти факторных odd
  log-response. Signed directional share и residual не являются
  интервенционным доказательством медиации. Ниже уровня разрешения — отказ.
* Дополнительный локальный энергетический шлюз
  `L²/(L²+N²+R²) >= 0.5` (включает рекуррентное поле), сохраняются
  зональный порог 0.8, curvature, физическое соответствие источников,
  chemical admissibility, минимальный directional gain и согласованность
  двух последних уровней. Положительный итог максимум hypothesis_only,
  не запись энграммы/навыка.
* `audit.py`, `test_adaptive.py`, `verify_receipt.py`: paired fixed vs adaptive
  на одинаковом anchor, 3 role laws (3,97,17), controlled fixture seed19
  tiny CPU Flat 2×32, vocab9. h=7 зарегистрирован HMT11 до rollout.
  Новые boundary/forms не представляют независимый модельный перенос;
  первые три разрешённых источника historical roles исключены, роль 17
  проверяет альтернативные формы, исключая 6 форм HMT12. Raw receipt
  offline проверяет физические массивы, календари, score metrics и hashes;
  не перезапускает Flat и не доказывает происхождение всего state.
* CI: `.github/workflows/hmt-adaptive-resonance.yml` требует точные
  независимо reviewed native bytes; не изменяет существующий production
  runtime, master checkpoint, HMT12 или trainer.

## Последующая квалификация

Локальные adversarial unit tests: 6 passed, 1 native test skipped (нет
PyTorch в локальном sandbox). Реальные CPU тесты и paired campaign
запускаются в отдельном GitHub Actions job; статус до получения результата
не считать PASS. Не выдавать forecast до rehearsal за предсказание
online. Следующий шаг — научиться предсказывать событие из состояния
до rehearsal и проверить на независимых owner seeds; только после этого
переходить к защищённому readout/engram credit и тесту G3.

Synthetic audit: 96/96 зарегистрированных случаев (8 seeds × 12
механизмов): 24 ожидаемых hypothesis_only (positive/single/metabolic);
8 no_local_delivery, 8 chemistry отказов, 56/56 ложных/неполезных
эффектов отказаны. Это тесты контрактов, **не научный результат Flat**.

### Повторная диагностика HMT12 (offline, не новый rollout)

Взяты исходные raw frames из [HMT12 artifact 18367183233](https://github.com/GitMaxer/lane1beta/actions/runs/53056915876/artifacts/18367183233),
JSON SHA256 `7f3da7f8b28a641eff4f535042fb6083ba52b53c35a0b72706245f42678fe96c`.
Календарь `rendezvous` переоценил шесть исходных baseline из
независимо проверенного старого receipt. Для обеих ролей (3 и 97):

| Source tick | Delivered relative ticks | Решение ASER | Early / aligned |
|---|---|---|---|
| 19 | 3 | high-ladder chemistry refused, 8/8 blocked | — |
| 22 | none | no_local_delivery | — |
| 28 | 3,5,6,8 | ready | 2,4 / 3,5 |

Локальная доля полной odd-energy у исходного aligned HMT12:
tick19 — 0.1290–0.1293 для role3 и 0.4652–0.4653 для role97;
tick22 — 0; tick28 — 0.6642–0.6666. Поэтому ровно 6/18 прежних
aligned уровней достигают нового порога 0.5. Это объясняет,
почему zonal-only gate недостаточен. Новый календарь **не исполнялся**
в этом offline replay; отдельно тестируется в реальном paired CPU CI.

## Нативная квалификация — PASS (01.01.2027)

Реальное исполнение на commit `b2409dfaf5f964729825d983f9770f20065d2103`:
[HMT13 Adaptive Resonance run 53069453903](https://github.com/GitMaxer/lane1beta/actions/runs/53069453903),
7/7 CPU tests, полный paired campaign, строгий raw verifier, synthetic controls
и опубликовавшиеся artifacts — все шаги SUCCESS.
[Проверенный артефакт 18372562555](https://github.com/GitMaxer/lane1beta/actions/runs/53069453903/artifacts/18372562555):
ZIP 2 431 173 bytes, SHA256 `dd8b89938b9fea583757d2df42fa9db350ddadae3b72c3e2158ce2f2f427fa5f`;
JSON 9 686 723 bytes, SHA256 `364e06a1281877c7ac46c4e7760e2d837c735d3fa7b9eb31696b47da8b424c43`.
Native code exact, seed19, small CPU Flat 2×32, vocab9, target7.
Роли 3 и 97 по три границы, роль 17 две новые формы (1,7) и (4,6).
96 source ticks, дополнительно 192 реального legacy parity, 1408 парных
probe ticks. 8/8 rollback, 8/8 парных контролей exact; 0 qualified skills.

| Actual measure | Shared fixed | Shared adaptive |
|---|---:|---:|
| Physical probe ticks | 896 | 512 |
| Source boundaries admitted to signed probes | 8 | 4 |
| Matched phase contrasts | 12/24 | 12/12 |
| Topology exact (both phases) | 48/48 | 24/24 |
| Chemically admitted (both phases) | 44/48 | 24/24 |
| Aligned graded local response | 6 | 6 |
| Aligned full locality >=0.5 | 9 | 9 |
| Aligned reconstructed factor response | 18 | 12 |
| Max target gain | 2.23219e-5 | 1.22972e-5 |
| Qualified hypotheses / actual skills | 0 / 0 | 0 / 0 |

Adaptive −42.86% physical ticks относительно реально исполненного already
optimized shared fixed. Относительно 8 × 192 legacy full windows — 512/1536
(−66.67%, арифметика эквивалентного старого бюджета, не замер whole-organism
wall-clock). Дополнительно прямой legacy replay на одной actual границе
role3 tick19: 192→112, 24/24 arm identities совпадают, evidence_sha у обеих
`3d4b3d9cf98b86a07b020afb1b4452366a93360c3af6fc7449e885e498a231d2`.
Отказано 2 химически и 2 без локального события; ни один из этих отказов
не исключил старый qualifying local response. Adaptive grade-local 6
на исторических ролях; на новой role17 0/6: 5 nonlocal_zonal_amplitude,
1 local_amplitude_below_floor. 0 winner changes.

Все 5960 delivered-cell occurrences восстанавливаются формулой с
точным нулевым FP32 amplitude residual. 30/30 наблюдаемых aligned
локальных факторных откликов reconstructed (18 fixed, 12 adaptive);
router directional share 0.999428–1.000273, остальные четыре signed
share =0 на этих support, max relative log residual 0.00316433
(0.3164%). В ранних фазах residual может быть выше из-за малого odd
response. Это сильная **алгебраическая** локализация: в данном контролируемом
панеле наблюдаемое изменение амплитуды соответствует маршрутизатору,
а не изменению ATP/ADO, NE или release. Не доказывает causal mediation,
не отменяет химию как gate. На role3 tick28 local-per-dose advantage
121.0–137.9×, role97 tick28 11.19–11.40×, но readout не проходит минимум
1e-4. Role17 tick10 ratio <1, tick13 ~19.6–20.0 при недостаточной
зональной локальности. **Нет разрешения на запись навыка или default enable.**

### Независимая переносимая проверка

Первоначальный строгий verifier PASS в CI (все 16 режимов и 1408 кадров).
После скачивания артефакта на NumPy 2.3.5 обнаружены различия последних
бит FP64 в derived norms/ratios/shares (например 4.44e-16 в signed share
и 3.42e-15 в relative residual). Это не изменение physical source.
Внесён явный `--portable` (default остаётся **strict**): raw frame hashes,
observation identity, stored evidence hash, categorical verdicts,
schedule, budget, source geometry и FP32 validation остаются exact;
только пересчитанные derived FP64 scalar сравниваются с rel_tol=1e-12,
abs_tol=1e-14. Сравнение summary с записанным receipt также exact.
Локальный результат 8/8 pairs, 1408/1408 frames; derived evidence hash
побайтно совпал у 5/16 режимов, остальные 11/16 совпали по указанным
числовым допускам при exact original stored SHA. Не считать portable
проверку побайтным rerun. Дополнительный локальный контракт tamper
строго проверяет stored digest и отказ при реальном изменении метрики.
7 local tests PASS, native test skipped только на локальной машине
(он ранее прошёл в CI). См. `native_verified_summary.json`.

## Следующая приоритетная архитектура

HMT14: Predictive Neuro-Metabolic Event Horizon & Source-Disjoint Credit
Transport. Перенести выученный event hazard до rehearsal, калибровать на
действительно независимых weight seeds и source forms; сравнивать
контролируемую локальность с защитой readout. Вторая приоритетная задача:
отдельно исследовать ATP/ADO как допуск/сохранение долгого навыка и
нейрометаболически ограниченный причинный credit, не увеличивая слепо
амплитуду router. Сначала решить 0/6 на новых формах role17, лишь после
source-disjoint skill/eos acquisition и review точных runtime bytes
обсуждать production enable и G3 GPU.
