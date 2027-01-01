# Orange · автономный час 31.12.2026 (15:59–16:59 EET)

Старт Orange 19cc1945d2357ae1cd61e227ee6afb878c3773a4, Wave18 3ea81a6. Изолированная разработка M389–M412 (**24 research phase IDs**, не 24 production features). Три синхронизации: Wave19 14e1788 (два усиленных контракта приняты), HMT‑64 33382ac и HMT‑2 0f57302. Последняя проверка merge: 15,275 shared tree entries byte-identical; 1,120 Orange-only retained. Общая ветка и main не изменены мной. Последний shared на момент подготовки отчёта 0f57302a9748a0b22c1fe43751835779d49b0dc5, main e21f0cb24a883749340c5f1c8e00e31f7bf3786c. Native Wave42 source gate не ослаблялся.

## Результаты для развиваемого ядра

| Исследование | Подтверждённое |
|---|---|
| [M389](M389_REPORT_RU.md)–[M390](M390_REPORT_RU.md) | FIT/CAL/HELD прогноз отдельно от доказанного факта; 3/3 искусственных переименований raw evidence больше не повышают статус. 108/108 текущих восстановленных записей exact. |
| [M391](M391_REPORT_RU.md) | 3 native Flat, 6 сравнений: legacy alias и legitimate corroboration физически совпадали; provenance must precede physical admission. 6/6 branch, 4/6 spike differences при валидном поле vs zero. |
| [M392](M392_REPORT_RU.md)–[M394](M394_REPORT_RU.md) | Active discrete strategy хуже prior; continuous shrinkage даёт слабый NLL gain .51483→.50567, но не categorical advantage. 168/168 CAL revocations blocked, FIT exact. |
| [M395](M395_REPORT_RU.md)–[M397](M396_M397_REPORT_RU.md) | Реальный нативный контекст не превзошёл сильный same-authority control убедительно. FIT channel-adaptive graph learned structure (accelerometer strength .684/.665/.740, gyro ≈0); two-query NLL .53469→.52439, не accuracy/default. |
| [M398](M398_REPORT_RU.md)–[M399](M399_REPORT_RU.md) | Без endpoint labels, 6 opaque actions, 60 candidate signed topologies: 46/48 qualified and correct, 0/48 within-participant shuffled после permutation maxstat. HELD consistency 36/46; repeated splits 29 participants, **не 48 независимых cohort**. |
| [M400](M400_REPORT_RU.md) | Rank2 triangular vs rank3 inverse-only: 19/24 real qualified exact, 0/24 shuffled; отдельные synthetic 12+12 exact обеих rank families, не forced rank2. |
| [M401](M401_REPORT_RU.md)–[M403](M402_M403_REPORT_RU.md) | 15/15 правильных найденных two-hop plans, численный transfer хуже prior; CAL-B guard уменьшает вред, не выигрывает prior. В M403 весь 6-й action отсутствовал в FIT/CAL: 14/24 qualified exact topology, 0/24 shuffled; held zero-shot reverse 426/588, composed353, zero199. |
| [M404](M404_M408_REPORT_RU.md) | 4 native Flat, 28 held comparisons, 2 panel refusals до физики. Reverse branch ближе teacher vs wrong 19/28; **не лучше population inverse**. No speech claim. |
| [M405–M408](M404_M408_REPORT_RU.md) | Реальный GPT2 HMT capture 8392 rows, 0/96 lexical uniform shifts; exact source-bound local transform 384/384 искусственных shift, alias/revoke selective. M407 4,824,672 exact scored rows, 1536/1536 topk, 9.66–11.92× vs packed bitset (score), 5.87–6.74× topk. M408 15,360 actual captures, exact 614,400 addresses/983,040 coords, 4.61–5.07× source compilation vs same output. |
| [M409](M409_DETACHED_HMT_LAYOUT_REPORT_RU.md) | Отдельная исследовательская альтернатива для HMT: previous reviewed 233-file native runtime hash exact, 15/15 tests, 12,288/12,288 source capture rows identical. Не изменён upstream и не заявлен Wave42 consumer pass. |
| [M410–M412](M410_M412_REPORT_RU.md) | Exact cold palette −26% raw addresses; warm palette postings −38% logical hot buffers, но 1.8× slower topk vs M407; combinadic v2 cold archive 1.312 MB vs raw 2.010 MB (−34.7%), v2 restore медленнее; 6,030,840 addresses and 9,649,344 HMT coords exact в каждой из M410/M412. |

## Независимость, физические границы, тесты

В часе 10 реальных малых Flat по M391/M395/M404, 6724 experimental physical ticks +640 warm ticks в прежнем неизменённом изолированном M263 candidate (до HMT). Это физическая проверка source-conditioned fields, не native speech/free generation. Нативное преимущество семантики над сильным равным контролем не доказано. В M404 population inverse baseline лучше current-observer mean branch fidelity. Не выдавать synthetic graph rank tests или modeled HMT-2 chemistry за реальные биофизические тики.

На последней HMT-2 синхронизации: **45/45** targeted Orange regression tests (20 test modules изменённых/новых в цикле); **15/15 HMT-1**, **12/12 HMT-2** включая ранее пропущенные actual Torch encoder/physiology fixtures; 72/72 вместе. Это не полный production CI. HMT-2 source fixture — snapshot bridge, не полная Cortex/Mesh dynamical qualification.

CI: на HMT-64 shared Tests [52983341847 job 164047641687](https://github.com/GitMaxer/lane1beta/actions/runs/52983341847/job/164047641687), Orange [52983724950 job 164048924867](https://github.com/GitMaxer/lane1beta/actions/runs/52983724950/job/164048924867) остановились *до тестов* на Wave42 **unreviewed CRITICALITY native runtime package/consumer bytes**, syntax pass. Последняя HMT-2 синхронизация запускает CI заново; exact latest run проверить отдельно. M409 показывает детачированную альтернативу без изменения runtime bytes (consumer gate ещё требует review). Не обходить gate, не включать HMT defaults без независимой квалификации.

## Приоритет следующей фазы

1. Согласовать reviewed или detached HMT placement, затем проверка source-qualification с реальными consumer bytes.
2. Strongest engineering adoption candidates: M407 для throughput, M408 как source capture candidate, M410/M412 для cold storage, M411 только при memory pressure. Не равно ускорению полного организма/GPU/энергии.
3. Strongest knowledge research: M398/M399 → M400 → M403 (неизмеренная переменная), признавая shape assumptions и HELD denominator; устранить native semantic/physical advantage barrier, не подменять его source lookup. Не домножать synthetic proof.
4. Conditional HAPT effect composition остаётся неустойчивой; не включать M392/M401/M402 default. HMT shift calibration не квалифицировал ни одного реального morphology module в M405. Новые спектры HMT-2 требуют independently measured semantic/retention benchmarks.

Цикл завершает активную разработку к заданному сроку; осталась проверка CI точного опубликованного SHA.
