# Blue HMCE Engineering — рабочий прототип типизированной геометрии V1

## Точный источник и границы

HMCE donor `ba94d96c1f06011e464bf6939a76c1fd04eea77b`, UKC shared `e6b2d20d6ff68846b574e15449f482e994f4e1d4`. Использованы принципы HMCE Typed Atlas, H2 (разреженные обучаемые межблочные карты), H7 (раздельные сведения/координаты и отказ), а также отрицательный нативный H3 (matched angle sham не уступил полезной геометрии — не считать различимость доказательством знания). Код разработан в независимом исследовательском каталоге, не изменяет runtime, CA3, Cortex/Mesh, SLL или main. Нативный интерфейс 64 FP32 координаты, но внутренняя typed source ledger + обучаемые карты отдельны и могут быть шире общих 64D.

## Реализовано

- `Observation` содержит только источник, ревизию, исходные UTF-8 bytes и точные spans. Identity — точный literal, без эвристического отождествления, стабильный anchor. Source ID не участвует в кодировании.
- A: наблюдаемое численное свойство с фиксированной unit/normalization schema; число извлекается из literal или детерминированное измерение actual bytes (length/position). Различаются известный ноль, unknown и конфликт; диапазоны не оцениваются на heldout.
- B: многометочные признаки с подтверждением literal либо явно написанного отсутствия, отдельное состояние конфликта. Unknown не подменяется отрицанием. Ни target token, ни правильный ответ, ни целевая роль не предусмотрены API.
- Role/context/path: точные наблюдаемые literal markers из источника; context без порядка, path с хронологическим порядком непересекающихся spans. Эти признаки **предоставленные исходные свидетельства**, не отождествляются с автономно полученным знанием.
- Конфигурируемый `Layout` 20/10/10/8/8/8 по умолчанию (identity/A/B/role/context/path) с любыми положительными ширинами, суммарно 64. Ролевой и контекстный блок не перезаписывают identity; мосты никогда не направлены в identity.
- FIT/CAL раздельны по source ID даже при нескольких identity spans в одном источнике, вес одного источника распределён между наблюдениями; ревизии заменяют активную запись и инвалидируют модель. Отзыв и cap в source/revision/field/row ledger. Обучение и fit не получают heldout; encode не меняет модель/ledger.
- Разреженный adaptive bridge — направленные ridge maps между типизированными блоками. Выбор из FIT по относительному снижению ошибки, квалификация CAL по минимуму независимых источников и наблюдаемому снижению ошибки; число входящих каналов и коэффициентов ограничено. Dense обучается по всем legal source blocks; dense_matched residual-rank факторизация имеет не больше коэффициентов, чем бюджет adaptive по каждому destination. Варианты fixed, A-only, B-only, stock, sham.
- Предсказанный residual в наблюдаемом блоке ограничивается долей исходной нормы (default ≤0.25), local identity не изменяется. Missing destination не заполняется «знанием»; прогноз не становится observation. Это локальная карта, не утверждение независимости всех downstream состояний.
- Опциональная 64D native transport: bounded-angle геодезия исходного float32 query и typed residual (identity уже учитывается в отдельной typed координате, native query не объявляется разложимым по typed блокам). Stock возвращает exact bytes. Sham использует фиксированный seeded permutation/signs той же adaptive residual геометрии, сохраняет norm/angle, не использует ответы. Zero/base no residual остаются exact stock (нет принудительного возбуждения). Native query сам по себе может менять identity perception после transport; это требует actual CA3/Mesh checks.
- Readonly `GeometryReceipt`, exact SHA для исходника/typed/native/model, block diagnostics. `bridge_snapshot()` — отдельный detached JSON с FP64 matrices, shapes, hashes, active evidence, cal support; `verify_bridge_snapshot` сравнивает с текущей реконструированной моделью, не принимает внешнюю authority.

## Проверка

```bash
cd experiments/knowledge_core_unification/blue_hmce_engineering
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_typed_geometry.py
```

**26/26 PASS**, независимые исходные инварианты. CPU numpy 2.3.5. Проверены: стабильность identity во всех режимах и при ролевом сдвиге, точность UTF8 provenance, запрет подставленных A/B claims, unknown/absence/conflict, source-group separation, revocation/revision invalidation, bounded caps, непереобучаемость encode, readonly snapshot, запрет выдуманных отсутствующих свойств, ненулевой sparse bridge на контролируемых calibration-bearing данных, budget-matched dense, равные норму/угол sham, нулевой вход и native stock byte parity. Это **синтетический/компонентный набор**, не нативное обучение и не свободная генерация. Нативный интеграционный тест, source-disjoint геометрический benchmark и самостоятельное развитие/retirement мостов выполняются в соседних исследовательских каталогах Blue; до их завершения V1 не квалифицирован как полноценное ядро.

## Ограничения

Ручное явное выделение literal spans/axis schema — интерфейс структурированных наблюдений, а не автономная грамматика. Presence distinction хранится в source ledger, компактные коды 64D могут сталкиваться (не доказана инъективность). Разреженность — подсчёт параметров, не измерение энергии/Mesh тактов; equal-budget dense low-rank control отличается классом гипотез. Fixed/stock без base query — независимая typed и identity-only геометрия, не stock UKC behavior. `fit()` выполняется явным оператором после новых наблюдений, пока не online biological self-organization. Обучаемые связи пока общие, роль/контекст могут быть source blocks, локальная адаптация bridge per context не доказана. Запрещены default promotion, inference answer steering и смысловые claims без actual native full-vocab learned EOS, retention, role-swap and matched sham на независимых seed.
