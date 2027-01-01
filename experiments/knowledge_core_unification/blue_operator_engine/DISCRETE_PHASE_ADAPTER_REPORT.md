# BLUE — точный discrete-grid phase adapter на границе C / Prepared

## Контракт и инженерная реализация

`discrete_phase_adapter.py` — отдельный opt-in численный reader поверх существующих `KnowledgeFrame(64D)`, `OperatorBank`, `Program`, `Phase`, `ZonePage`, `PreparedResonator`, `PreparedModelHandle`, `Cost` и `WorkBudget`; **ни один default/core файл не изменён**. Декларация каждого оператора должна предъявлять exact `GridTransform` (p + integer shifts mod B, gain1) и побитово совпадающее детерминистическое `PhasePermutation` зеркало в настоящем Bank. Принимаются только явные последовательные, непустые, чистые `Phase` цепочки от одного исходного поля до выхода; ветвление, Join/Bind, arbitrary continuous unitary, physical/HKB effects. Optimizer не пытается узнать дискретную сетку по похожим углам continuous модели. Program path и original scalar cost сохраняются в отдельном `GridPageReceipt`, `execution_permitted=False`.

Три явно различающихся режима:

1. **Cartesian exact**: если каждый integer grid shift оператора соответствует 0/90/180/270°, signed real-coordinate gather/swap выполняется без trigonometric float multiply. Для этого допустимо произвольное вещественное C h; фаза **входа** не должна лежать на сетке, поскольку преобразование само точно алгебраически выражается перестановкой и знаком. Амплитуды, координаты, нули и signed zeros сохраняются (inverse field roundtrip побитовый). Composed и ordered sequential Cartesian equivalent bitwise; AB/BA могут отличаться. Не переносить этот точный backend на не-quadrantal или произвольные continuous операции. Existing float PhasePermutation может давать roundoff от np.exp; не объявляется побитово эквивалентным Cartesian.
2. **Event exact**: `ExactGridField` проверяет явно предъявленный `SpikeEvents` (shape, bins, amplitude codes, max amplitude) с исходным `KnowledgeFrame` **побитовым** roundtrip через canonical decoder. Любое несовпадение фазы, амплитуды или даже представления чисел — отказ. Нет скрытой квантизации/округления в reader. На exact grid payload композиция и inverse целочисленные, byte-identical vs последовательные события, включая amplitude codes. Phase-only допустим только если действительно восстанавливает всё исходное поле (unit amplitude fixture проверен отдельно). Для невыразимого input: отказ или явный fallback.
3. **Continuous fallback**: при отсутствии valid certificate или невозможности выбранной exact операции, только при explicit `allow_fallback=True` весь read выполняется обычным `PreparedResonator.read` с исходным h, **не** с преобразованным/округлённым h и не со смешанными перераспределёнными gates. Возвращается исходный `PreparedRead`, Cost и original node provenance. Exact режимы возвращают отдельный `GridRead` с совместимыми численными полями frame_identity/selected/values/costs, но не выдумывают DAG node receipts.

Каждое наблюдение внешнего g открывает новую read-local pure область. Canonical compile prepass допускает уже объявленные короткие слова до длинных, чтобы безопасно переиспользовать admitted prefix; выбор страницы, её ordered path и gate неизменны. Все page values вычисляются независимо; совпадающие exact transforms могут делить numeric compiled object, но не одну output/evidence запись. Порядок операторов не переставляется, отдельные page receipts содержат исходный путь, source field и стоимость. В рамках следующего read / ZAP observation не сохраняются никакие transform caches. Scope включает source generation, immutable frame digest, source field, model generation digest и отдельный segment. `PinnedDiscreteSession` дополнительно проверяет owner/generation/query/frame/monotonic logical tick, закрывается при authority/unknown opaque boundary, stale model/source или неправильном tick. Это не счётчик физических тактов; caller must report actual boundaries. Registered model pin использует настоящую `PreparedGeneration.structure_current`, проверяет и собственную immutable adapter structure. Новая generation требует re-registration. Ни одна запись не получает HKB authority.

`OperatorRuntime` сейчас требует `PreparedModelHandle(PreparedResonator)` и настоящий подготовленный DAG. Adapter сохраняет genuine reference handle и проверен на численную совместимость, но **не подменён** внутри существующего runtime как будто он DAG. Fallback/reference проходят существующее Runtime API; exact modes — optional explicit detached reader, дальнейшая интеграция потребует отдельного квалифицированного runtime contract.

### Admission и счётчики

Legacy `WorkBudget` остаётся обязательным для `Cost`; новые типы integer/event work не маскируются под FFT или complex multiplications. `DiscreteBudget` требует **все** точные logical counters: composition gathers/add/modulo, canonical key bytes written, byte payload регистрации нового read-local банка, event permutation validation/inverse ordering/items/index/time/modulo/duplicate/payload work, event decoder/amplitude payload, signed Cartesian terms и source certificate comparison. Sort items — количество элементов, поступивших в сортировку, не число процессорных сравнений. Source certificate creation требует separate explicit budget before decode/byte comparison; cost раскрыт, повторный read не переквантует исходный h. `quote()` до выполнения квалифицирует signature, g, mode/certificates, лимиты declared program cost (и aggregate read cost), depth, distinct transforms, receipts и conservative aggregate numeric capacity. Она не рассчитывает на hit cache: worst-case independent page composition, а actual accounting использует measured compile steps. Сравнение quote≥actual и budget.require для обеих систем. Совпадающие алгебраические пути не уменьшают исходную declared program cost. Quote/provenance hashing/Python bookkeeping не являются полным счётчиком CPU instructions или wall time; latency измерена отдельно. Conservative capacity может отказать, даже если некоторые ещё не вычисленные пути совпали бы; это предпочтительнее нарушения work cap.

## Реальные source C и detached fixture

Использован уже существующий воспроизводимый архив `query_session_evidence.json.xz`, SHA-256 `dc343291540cf61ae3027c1a38a36cdd2de9a65b4b8d3c66f7a66b108f83ebf8`, actual C source из владельцев **12149 /12157**: 148 ранее измеренных sequence записей, 51 уникальный h (30/21). Для каждой архивной записи exact `KnowledgeFrame.identity` совпал с ранее сохранённым identity всех reads. **Новые физические owner/ticks не создавались**. Набор 12 pure phase pages, их memory matrices и independent gates — новый искусственный detached numerical fixture (по 4 пути на каждое настоящее 24/24/16 поле), не уже обученные реальные HKB pages или физический ZAP. Эксперимент проверяет совместимость operator library с настоящими C inputs, не выражение знания в организме.

### Отрицательное: event encoding не совместим с реальным необработанным C

На 51 actual h **153/153** полей отказаны при попытке побитового event certificate с B32, amp16; **153/153** также отказаны с phase-only. Phase-only теряет scaling (медиана relative field error 5.12064), нельзя упрощать C до одинаковых амплитуд. Explicit projection B32/amp16 в **новый detached frame** даёт median h error 5.7333%, max6.8905%; projected-vs-raw synthetic full page resonance median 5.4710%, max23.6975%. Исходный C h никогда не менялся, projected frame имеет другой identity, его 153 exact certificates не выдавались за actual raw C. Raw `mode='event'` отказался 153/153 reads без certificate; разрешённый continuous fallback на исходном raw h побитово совпал с обычным prepared output и Cost 153/153. Actual existing `AdaptiveOperatorRuntime` fixed/reference handle на 2 архивных владельцах дал 2/2 точных full page parity, без выполнения физического тика.

### Положительное: exact numerical interoperability

| Backend, источник | Reads | Page outputs bitwise vs strong ordered sequential | Inverse fields exact | Max relative float Prepared mismatch |
|---|---:|---:|---:|---:|
| Exact Cartesian, actual raw C |153|867/867|153/153|4.874e−16|
| Exact event, detached projected C |153|867/867|153/153|1.182e−15|

Для всех страниц exact ordered-word and composed outputs SHA совпали; event payload SHA также exact. Контроли используют одинаковый source, gates, page memory, declared path costs и общий cap legacy+discrete для composed/sequential/prepared. Canonical cache hit164 на mode (только внутри одного pure read, разные identity-слова сохраняют receipts); явный AB/BA отличается integer transform. Сравнивались gates с 1,4,12 страницами. Actual raw h побитово сохранён на каждой проверке; inverse относится к оператору, а не неинвертируемому page memory multiplication. Pinned session на каждом владельце проверил новую область после declared native boundary и отказ старой authority, только simulated logical ordinals.

## Цена (CPU, честное отрицательное время)

На каждую точную mode в 153 reads: canonical action phase_channels 9232 против independent ordered sequential23056, strong existing Prepared DAG17580. Integer compile work после коротких допущенных префиксов:19472 gather/add/modulo на каждый соответствующий counter (вместо 23056 без prefix); read-local bank registration hashed payload344007/344015 B aggregate cart/event. Т.е. уменьшение числа final phase actions не означает уменьшение всех операций; composition и preflight учтены отдельно и reuse не переносится через новый gate. Extra Cartesian sign/validation и event sort/decode work сохранены в receipts; один `Cost.counted` без `DiscreteWork` был бы недостоверным сравнением.

| Median read CPU μs, 51 unique actual C × 3 gate panels | Composed exact | Sequential exact | Existing Prepared float |
|---|---:|---:|---:|
| cartesian raw |539.10|381.88|285.31|
| event projected |688.32|568.33|275.86|

Медианы по per-read median из трёх повторов; включая read-local composition и gate/work admission, source projection/certificate establishment отдельно и не скрыты. Даже при 12 pages Cartesian composed1168.85 vs exact sequential1011.11 vs prepared616.22 μs; event1545.09 vs1534.76 vs614.04. **Не CPU speedup**. Доказана взаимосовместимость и точность на соответствующем домене; latency advantage должен появиться только при отдельной аппаратной/операторной реализации или другом режиме экономии, не посредством слияния физических тиков. 0 native ticks, GPU не использован.

## Воспроизведение

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
M=experiments.knowledge_core_unification.blue_operator_engine
D=experiments/knowledge_core_unification/blue_operator_engine
python -m unittest "$M.test_discrete_phase_adapter" "$M.test_canonical_operator_paths" "$M.test_engine" "$M.test_prepared" "$M.test_work_budget" "$M.test_operator_runtime" -q
python -m "$M.benchmark_discrete_phase_adapter" --archive "$D/query_session_evidence.json.xz" --output /tmp/discrete-phase.json.xz
```

9/9 adapter tests; combined existing engine/prepared/work_budget/runtime plus canonical adapter tests 38/38. `discrete_phase_adapter_evidence.json.xz`: полный источник archive SHA + 51 source h and identity, distinct projected h, integer events/amplitude codes, all per-page exact receipts and own scopes/cost, explicit same caps, raw timing and fallback/revision checks. No external credentials, target-token selection, native weight update or branch writes. **Рекомендация**: сохранять quarter-turn Cartesian как квалифицированное exact подсемейство на настоящем C, explicit-grid event reader только при lossless source certificate. Не заменять continuous C через квантизацию ради красивой целочисленной алгебры. Default `OperatorRuntime` оставить без изменений; дальнейшая интеграция требует явного договора с physical owner и отдельной нативной причинной проверки.
