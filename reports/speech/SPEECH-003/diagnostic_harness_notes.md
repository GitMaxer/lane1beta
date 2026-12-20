# Диагностический harness: исправленные методические ошибки

В этот пакет вошёл автономный диагностический runner run_diagnostics.py. Он не меняет production source. Harness специально меняет только способы сравнения/нормализации диагностических данных.

1. Парный target leakage control теперь использует один и тот же stimulus, prefix, wave index, runtime snapshot, начальные веса и seed. Текущий target различается только после общей части; target IDs отсутствуют в stimulus, объединённый словарь целей создаётся одинаково заранее.
2. Fingerprint-контроль канонизирует только process-local id(tensor)/data_ptr() под apical episode memory stamp. Числовые значения, shape и прочие поля состояния сравниваются без маскировки. Raw fingerprints остаются в данных для аудита.
3. Trace-on/off генерация исключает диагностические fixed-continuation branches, которые не принадлежат обычному генерационному пути. Выбор токенов, decoder logits/features, tick clocks и rollback сравниваются на основном маршруте.
4. Дополнительная трасса teacher-forced/direct/trainer начинает все варианты из одного export_runtime_state и стартовых весов. Отдельно записываются diverging preparation state и target-dependent updates; совпадение начального snapshot не выдаётся за полную route parity.

Основной результат matched-target leakage control — VERIFIED_CONTROL: точное равенство состояния перед target update, нулевые max absolute deltas logits/features и ненулевые tensors в обоих arms.

Вне production не создавались альтернативные нейронные уравнения или искусственная стимуляция. Calibration fixture не подменялась для основного воспроизведения.
