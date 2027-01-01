# BLUE — Conservative baseline-backed operator arbitration

## Вывод

**Не включать как обязательный маршрут.** Механизм сохраняет сильное статическое решение при недостаточных наблюдениях, обнаруживает выраженную смену режима в независимом контролируемом процессе и существенно уменьшает цену проб после квалификации. Но на новых комбинациях реальных native SDR консервативный арбитр **ни разу не допустил смену оператора на HELD**. Это корректный отрицательный результат, не причинный прирост знания. Для production оставить static context; кандидат opt-in для длительной калибровки и детекции реальной смены режима.

## Механизм

`BaselineBackedSelector` получает доступный baseline, определённый только из наблюдаемого контекста и предварительных CAL результатов. Выбор производится до результата; `observe` принимает один скаляр после фактически выбранного действия. Неизвестный результат снимается через `abandon`. Весь h остаётся неизменным, на inference нет создания карт, изменения статистики или доступа к правильному токену. 

- Независимая ограниченная карта контекста + baseline + множество доступных по бюджету операторов. Соседние прототипы квалифицируются cosine threshold; при переполнении нет эвикции старых карт. Неизвестный контекст оставляет baseline.
- Для каждой операции только скользящие последние 24 успеха, локальная статистика. Смена допускается при >=4 наблюдениях baseline и challengers и LCB(challenger)>UCB(baseline)+0.03+штраф стоимости при дефиците. Wilson-интервалы — **эвристика поддержки**, не формальная гарантия под адаптивным sampling.
- Наблюдаемое ухудшение baseline между половинами окна активирует более частые пробы, недавнюю историю и приоритет старых/необновлённых операторов. Это ограничено данной картой, не глобальный reset.
- Исходный probe 1/3, при дрейфе 1/2. Оптимизированный режим `adaptive_probes=True`: когда incumbent имеет достаточное преимущество над **всеми** соперниками, снижает частоту до sentinel 1/12. Drift отключает это послабление; остаются periodic baseline refresh и неизвестные результаты без придуманной награды.
- Контроль sham сохраняет baseline, бюджет, протокол наблюдений, циклически переставляет posterior-оценки challengers. Нельзя считать его выигрышем, если обе реализации отказались от вмешательства.
- 24 424 байта массивов для 32 карт, 5 операторов, 16D контекст; Python overhead не включён. Инференс-латентность выше прямого static.

## Native SDR: 8 независимых seed, 248 непересекающихся native token ID

Seeds 12401/12409/12413/12421 (первый алгоритм) и 12433/12437/12451/12457 (адаптивные пробы). Восемь отдельных банков по 31 реальному токену, **0 общих ID между банками и ранее исследованными selector fixtures**, канонические SDR из Flat. На каждый seed 18 объектов×9 отношений×4 контекста. По 648 уникальных tuple, в каждом контексте 72 FIT (обучение одинаковых пяти численных readout), 30 CAL-base (калибровка общего baseline), 30 CAL-online (одна выбранная операция и delayed scalar reward), 30 HELD. A — три контекста, B — четвёртый; старые и новые комбинации разделены, B не предъявляет старые tuples повторно. Это detached численный readout с реальными SDR, не физический тик и не эндогенное выделение роли.

Использованы два закона, conditional и additive, два уровня доступности обратной связи (1 и 25%, общий маскирующий процесс). Hard primitive-term budget 240 либо 1888 по одинаковой синтетической ATP/ADO; все чтения и online действия проверены actual <= declared <= budget. Этот счётчик не измеряет энергию, FLOP целиком или GPU. Static baseline выбирает по наблюдённым результатам первых 30 CAL в каждой доступной context/budget группе; static_full additionally видит все допустимые действия на следующих 30 CAL, поэтому имеет более дорогую калибровку, не HELD. Linear — предыдущий полный UCB с таким же одним scalar reward на каждую online строку, без CAL-base для выбора; HKB bank один.

Ниже агрегаты двух последовательных реализаций. Из-за отсутствия квалифицированного изменения обе консервативные версии в HELD идентичны своему baseline. Для полного разбиения см. `conservative_evidence_summary.json`.

| conditional, 100% feedback | A /720 | old B /720 | retained /A | new B /240 | noise /960 | HELD смены /960 |
|---|---:|---:|---:|---:|---:|---:|
| baseline |531|489|476/531|79|566|0|
| static full |531|489|475/531|81|568|113|
| conservative |531|489|476/531|79|566|0|
| conservative sham |531|489|476/531|79|566|0|
| linear |524|491|455/524|86|559|391|
| linear sham |329|351|289/329|85|421|863|
| fixed object |384|375|351/384|76|440|532|
| fixed relation |426|406|384/426|74|480|574|

При 25% feedback фактически доступны 235/960 online наблюдений: conservative по-прежнему 476/531 retained, old489, new79; linear 375/433 retained, old421, new75. Это преимущество **заданного baseline** при малом feedback, не адаптивной смены. На 100% feedback conservative реально изменял оператор в тренировочных пробах 251/960, на 25% — 59/960; HELD 0/960. Новые сочетания не улучшились. Среднее по seed медианного времени old B: baseline 9.3 µs, conservative 57.2 µs (100%). 

| additive, 100% feedback | A /720 | old B /720 | retained /A | new B /240 | noise /960 | HELD смены /960 |
|---|---:|---:|---:|---:|---:|---:|
| baseline |195|207|149/195|66|272|0|
| static full |195|216|159/195|69|291|434|
| conservative |195|207|149/195|66|272|0|
| conservative sham |195|207|149/195|66|272|0|
| linear |219|211|143/219|69|285|648|
| linear sham |191|227|144/191|61|295|655|
| fixed phase |228|218|175/228|77|296|670|

Additive weak, приблизительно chance 1/3. При 25% feedback conservative снова полностью baseline, linear 199+63 (old+new), static_full 216+69; нет gain. **Не выбирать по красивым цифрам probe stress.**

## Адверсариальный causal process (не обучение организма)

Два видимых контекста. В фазе A baseline "a" оптимален: скрытая вероятность reward [.92,.20,.10] и [.88,.25,.12] для двух контекстов. Static-optimal оставляет закон неизменным. В shift после 240 действий только второй контекст меняется на [.08,.12,.95], правильный challenger "c"; первый остаётся неизменным. При low budget доступен только "a" (нельзя обойти), в high budget доступны три действия. Общие псевдослучайные draws и feedback mask для всех arms, 480 действий/seed, результаты HELD policy checkpoint без обратной связи. Никакая скрытая вероятность не поступает в selector.

Исходный алгоритм на 4 seed в статически оптимальном мире сохранил оба высокобюджетных baseline 4/4 при обоих уровнях feedback. При смене режима в конце восстановил правильный high-budget c 4/4 и сохранил неизменный a 4/4; sham при 100% 0/4 c, 25% 0/4 c. Однако пробы дороги: даже при неизменном мире 1329/1920 фактических успехов против статического 1700/1920.

Предрегламентированная оптимизация sentinel проверена **парно** на свежих seed12433/37/51/57 (одни и те же draws для старого и нового алгоритмов):

| Мир / feedback | Исходный A+B успех /1920 | Sentinel A+B /1920 | Исходные probe | Sentinel probe | Последний правильный shift c /4 |
|---|---:|---:|---:|---:|---:|
| static optimal, 100% |1370|1601|505|184|—|
| static optimal, 25% |1390|1511|479|304|—|
| shift, 100% |1229|1427|539|265|4→4|
| shift, 25% |1199|1271|517|416|3→3|

В неизменном контексте финальный baseline 4/4 в каждом режиме. При полном feedback sentinel сократил probes 505→184 (−63.6%) и улучшил реально наблюдавшиеся успехи +231, однако прямой static на этих draws 1733/1920 всё равно лучше. При sparse shift 3/4, не всегда успевает приобрести новый маршрут. Это **свойство адаптивного управления** в известном процессе, не перенос скрытой семантики.

## Reproduction and receipts

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.test_conservative_selector
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_conservative_selector --assets /path/to/assets --out /tmp/cons.xz --seeds 12401 12409 12413 12421
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_conservative_selector --assets /path/to/assets --out /tmp/sentinel.xz --seeds 12433 12437 12451 12457 --adaptive-probes
```

8/8 unit regressions: immutable inference, finite/local receipt, sparse abstention, context+baseline+budget separation, no eviction, static optimal decline, supported switch, regime shift recovery, sentinel lower probes. Paired stress receipt `conservative_evidence_stress_pair.xz` generated by calling `stress(seed,scenario,rate,adaptive_probes)` on all 4 fresh seeds ×2 scenarios ×2 feedback levels ×2 probe variants. Full compressed source receipts retain numeric scores, plan IDs, chosen/observed feedback, digest source h, inference decisions, strict budget. Reproduction requires prior selector fixtures (token exclusion list); no protected/private data.

**Решение:** candidate сохраняется как исследовательский guard и диагностический механизм для потенциального нативного change-point study; раскрытие потенциала HKB не доказано. Дальнейший путь — наблюдать реальную физиологическую смену устойчивой эффективности с достаточными собственными обратными связями, не подставлять целевой token в router.
