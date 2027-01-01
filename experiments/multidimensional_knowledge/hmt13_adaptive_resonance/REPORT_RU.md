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
