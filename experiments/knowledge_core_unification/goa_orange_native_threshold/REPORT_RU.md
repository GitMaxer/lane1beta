# GOA-Orange N3 — эндогенный порог: первое реальное различие source-specific спайков

**Итог:** N2 дошел до малых непрерывных ветвевых изменений, не до спайков. N3 нашел **одно независимое held-физическое состояние из шести**, в котором полная *уже разрешенная* stock доза различает реальные источники на жестком native soma comparator. Первый переход воспроизведен без форсирования порога/тока, с одинаковыми basal bytes и фактическими дозами. После него действительно различаются MESH и source tags. Но 5/6 владельцев не показали этого даже при полном капе, а свободный ответ не изменился ни в одном из 24 сравнений. Это редкое причинное физическое различие, **не семантическая квалификация или основание активировать GOA в production**.

## Метод и границы

Exact source `fceeb620e3af4dd4660e9a85f2fa21547fc5f62f`, 19 exact Git blob/SHA в `SOURCE_PINS.json`, без модификации native runtime, HKB, ZAP, порогов, возбудимости, decoder, старого N2. Использованы N2 реальные source identity reconstruction lessons и native `get_vec64` role fields; словарь маленького Flat 9 токенов, 2×32, не автономный parser и не полноразмерный GPT-2. Третий источник снова не приобретается из-за отсутствия native token update. Correct-source означает идентичность наблюдаемого входа, не правильность ответа.

Actual G05 role qualification с **explicit actual activation pin** и исходными полями той же live authority. Wrong-source — другая реальная acquired page в той же зоне. Static C оставляет stock ZAP source-independent. Перед каждым вмешательством один и тот же strict native runtime parent, RNG, Θ, input, CA3, actual presented cue sequence, HKB. Stock read без GOA и zero-dose observe сравниваются отдельно. Max gain опции .2 **не повышает** gain банка; фактический bank.gain ≈.101290. Природные дозы образуют общие минимальные caps, затем 0.25/0.5/0.75/1.0 их значения, только снижение stock разрешенной дозы, без дополнительного тика/зоны или `set voltage/threshold/current`. Захват реальных `USNeuronPool.step` inputs, Vd/Va, V_s_pre_reset, химически/адаптивно модулированного theta_eff, refractory-before/down mask, emitted spikes. Совпадение фактического `margin>0 & eligible` с hard comparator проверено, invalid comparator rows = 0.

### Раздельная калибровка и HELD

4 calibration seed 13101, 13103, 13105, 13107, 8/12 actual pages, 748 физических тиков. Выбор среди 0/32/64/96 обычных stock warm ticks по заранее заданной медиане минимального абсолютного **eligible** soma comparator gap всего stock probe, без source outcome или ответа:

| Warm ticks | Median min gap, mV |
|---:|---:|
| 0 | 0.000687 |
| 32 | 1.020336 |
| 64 | **0.000263** |
| 96 | 0.855160 |

Замороженный выбор = **64**, тот же unfitted baseline; отдельного выигрыша адаптивного warm-state выбора здесь **нет**. 6 независимых held seeds 13109/13111/13113/13117/13119/13121, 12/18 actual acquire, 6/6 same-zone pairs и 6/6 G05 source-qualified. 1,884 held physical ticks, всего **2,632 первичных** cal+held ticks. 36 role reads (3,072 payload bytes), 6 reader-authority + 6 explicit G05 qualification calls; внутренние native prepare проверки не скрываются под этими числами.

## Дозозависимость и точная локализация

Все **24/24** matched comparisons имеют одинаковые requested/actual дозы по общим positive role slots, actual input/CA3 history/presented cues, clock. Всего 288/288 положительных слотов; 284/288 bitwise identical base afferents (4 различаются только *после* первого реального спайкового расхождения одного владельца). 21,504 парных comparator cell×tick, 19,082 common eligible. Branch V, basal conductance и soma margin изменились во всех 24. Без spike-divergence случаев медианный eligible margin RMS почти линейный по дозе:

| Доля common stock cap | Held matched | Margin RMS, mV, медиана без spike divergence | Spike-disagree owners | Изменение ответа |
|---:|---:|---:|---:|---:|
| .25 | 6/6 | 0.000164 | 0/6 | 0/6 |
| .50 | 6/6 | 0.000328 | 0/6 | 0/6 |
| .75 | 6/6 | 0.000493 | 0/6 | 0/6 |
| 1.0 | 6/6 | 0.000647 | **1/6** | 0/6 |

Без первого реального спайка максимальные MESH RMS ≤1.34×10⁻⁸, меняются лишь численные детали. Определенный в cal near-threshold gap на held stock 0.000275–0.002083 mV; но часть малых gaps находится не в затронутой роли/зоне или возмущение направлено от порога. Отношение `|δmargin|/|margin|` само по себе не доказывает пересечение знака. Bottleneck — **достижение нужного направления на реально доступной мембране**, а не чтение или перенос поля. При ≤.75 allowed dose ни одного common-eligible перехода, при полном капе один owner. Не усиливать физику сверх существующих ограничений и не выбирать held состояния задним числом.

### Редкий, но настоящий первый переход (seed 13119, full equal dose)

Зона 0. Geometry/branch activation, branch V, basal AMPA, Vd, pre-reset V и margin впервые расходятся на **tick121**. Va и theta_eff меняются на tick122; никаких изменений ext current. До и включая tick127 — **7/7 exact stock basal bytes**, одинаковые реальные doses, 541 common eligible cells, margin RMS .000774 mV / max .00503 mV. Первый actual spike divergence на tick127. Не условный `near threshold` score, а фактический hard comparator:

| Cell / tick | Stock margin / spike | Source-matched margin / spike | Wrong-source margin / spike |
|---|---|---|---|
| zone0 cell3 / 127 | −0.0015335 / 0 | −0.0005760 / 0 | **+0.0001640 / 1** |
| zone0 cell15 / 131 | +0.0027008 / 1 | +0.0026360 / 1 | **−0.0058212 / 0** |

Оба сравниваемых нейрона в eligible состоянии; первый переход имеет endpoint absolute margins ≥1e−4 mV (предрегистрационная классификация >20 ulps, не модификация порога). Source-matched и wrong-source **natural unadjusted stock caps** имеют те же crossing margins, то есть equal-dose reduction не изготовила событие. При .75 wrong-source margin первого нейрона еще отрицателен −0.0002594. После первого расхождения g_NMDA/g_GABA впервые меняются на tick128; второе пересечение tick131 вероятнее вторичное через рекуррентную физиологию. Не приписывать весь последующий margin RMS 0.766 mV / max14.636 mV прямой роли — это усиление после дискретного различия и reset. MESH RMS теперь .013743, первый MESH tick127, final_source tags расходятся на tick131. Source-matched spike trace целиком равен stock, wrong-source имеет две разные cell×tick активации. **Содержательный ответ не изменился** (в обоих `[4,4,4]`, token budget), поэтому преимущество источника не доказано. Wrong-source различие может быть неспецифически вредным, не полезным «знанием».

### Технический повтор, не новые независимые evidence

Два заранее *после наблюдения* технических повтора того же seed13119, по 314 физических тиков (628 дополнительно; весь выполненный бюджет с повторами 3,260). Первый повтор: все 4 threshold summaries и dose parity summaries точно равны. Второй: **168/168 измеряемых полей 14 arms** (вход/CA3, tokens/finish/ticks, branch/frame digests, полные comparator operands/маски/spikes, source+role+dose, native receipts) точны, HKB bank, tracked Θ и G05 selection точны. Fresh-owner полный native parent fingerprint **различается**, поэтому не заявлять идентичность всей реконструированной runtime или all-non-timing seal; причина полной metadata/digest разницы не локализована. В каждом отдельном paired run каждый arm восстанавливает *свой* точный parent. Оба повтора не увеличивают 1/6 независимый held знаменатель.

## Сохранность и инженерные рамки

Stock vs zero-dose observe **6/6** физически точны. Unrelated other-source stock before/after **6/6** точный native результат, comparator и state rollback. Но stock точного identity reconstruction + natural EOS у old source нет (0 из 6); **positive old skill retention не квалифицирован**. Все 84 held read arms non-empty, no_mesh_event=0; это не доказательство корректной речи. Native read median с rollback и замерами ~600–865 ms на совместно используемом CPU, сравнения задержек неустойчивы, не заявлять ускорение. Same live HKB memory, zero durable new memory; 13.7 MB raw captured diagnostic → 3.87 MB gzip (не C memory saving).

**Рекомендация:** граница soma threshold реальна и иногда достижима обычной source-selective дозой, однако эффект редок, мал в момент первого перехода и может переключить последующую реакцию вследствие неправильного источника. Следующий native критерий — независимый реальный outcome target (не лексический label), под который заранее FIT-ориентация выбирает причинно полезное направление при той же дозе, затем source-held проверка spike/MESH utility и положительного старого навыка. Не калибровать на HELD, не превращать усиление спайков в метрику смысла.

## Воспроизведение

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
 experiments/knowledge_core_unification/goa_orange_native_threshold/test_threshold.py \
 experiments/knowledge_core_unification/goa_orange_native_counterfactual/test_counterfactual.py \
 experiments/knowledge_core_unification/goa_orange_native/test_role_bridge.py
python -m unittest -q experiments.knowledge_core_unification.goa_orange_integration.test_native_selection
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native_threshold.threshold --stage calibrate > CAL.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native_threshold.threshold --stage held --calibration CAL.json > HELD.json
python -m experiments.knowledge_core_unification.goa_orange_native_threshold.aggregate CAL.json HELD.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native_threshold.replay CAL.json HELD.json --seed 13119
```

4 N3 component + 4 N2 +20 N1 pytest = **28/28**; current G05 unittest **6/6**. Actual native experiments separate. `CALIBRATION.json`, `HELD_RESULTS.json.gz`, `SUMMARY.json`, `REPLAY_FIRST.json`, `REPLAY_MEASURED.json`, `SOURCE_PINS.json` included, no private checkpoints and no native source guard bypass.
