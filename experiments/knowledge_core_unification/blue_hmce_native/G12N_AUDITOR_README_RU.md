# G12N независимый аудитор prospective raw

Добавление к уже замороженному runner, **не новый owner и не изменение исходного протокола**. `audit_novel_read_native.py` реконструирует действительные CA3 writer/source chains и четыре поля банка, exact исходные source/teacher schedules и actual clock/teacher/W/aux dose, фиксирует native free physical frames и actual pre-score read/score bytes, затем независимо восстанавливает target-free TRAIN-only fit/CAL и held eligibility. Для реально выполненных matched arms проверяет полные actual physical preparation/onset frames, native read/W/source owner, точное used read от replayed candidate/sham, native full-vocab score bytes, learned EOS и условную конкретную prior retention. Не восстанавливает отсутствующие W матрицы из score. Реальный donor `train_query` содержит preparatory physical frames, actual train clock/teacher position and credit receipts (не полный отдельный raw spike raster каждого TRAIN teacher tick); whole free physical frames сохраняются. Дополнительная полная train-frame telemetry не предполагается автоматически.

Audit не подменяет отсутствующий terminal: при missing/FAIL отчёт только observed prefix; если synthetic/fake terminal без настоящих A96/actual panels, отказ. При terminal `UNQUALIFIED_NO_GENUINELY_NOVEL_HELD` отдельно проверяет **actual prior/current held physically novel counts**, независимые от source chart/exclusive row/pair gating; название terminal говорит об отсутствии полностью qualified held, не обязательно о нуле любого физически нового read. Никакой эффективности из alias raw text.

4/4 synthetic auditor tests: expected partial, failed prefix, отказ выдуманному terminal, source protocol tamper, actual shape/hash receipt tamper. Это synthetic code tests, **не реальные G12N результаты**. Runtime ещё не запускался. После выделенного real owner audit raw или lossless receipts index:

```
PYTHONPATH=<BLUE>:<EXACT_SHARED_NEXT_NATIVE>:<BLUE/experiments/knowledge_core_unification/blue_hmce_native>:<BLUE/experiments/knowledge_core_unification/blue_hmce_relation_gate> \
python -B audit_novel_read_native.py NEW_RAW_OR_INDEX.json --out NEW_AUDIT.json
```

Сохранить raw/packed exact hashes и сравнить audit byte-exact. Не обновлять основную пререгистрацию после результата. Если audit не проходит, исходный raw и ошибка сохраняются, не заменять отсутствующие измерения.
