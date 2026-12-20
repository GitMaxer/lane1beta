# SPEECH-006R — независимая ревизия лаборатории

Статус: **STATIC_REVIEW_READY / MODEL_NOT_RUN**. Это исправленная исследовательская копия, не новый production release, не SPEECH-007.

## Что проверено

Исходный evidence: 14/14 SHA-256 + CRC32 записей, вложенный bundle: 176/176; оба ZIP CRC без ошибок. Исходный SHA-256 portable ZIP: ff8fb39a61eba1509832f88dc8f8434152012925b8c9920083eb33bd09a6683b. 10 исходных pure tests и 6 новых pure/mock tests прошли, py_compile прошёл. Модель не импортировалась/не запускалась. В Linux research environment Python 3.13.5, cgroup memory.max=4294967296 bytes, memory.current около 523–533 MB; при 55/40 policy effective cap примерно 1.50 GB, ниже 2 GB. PyArrow отсутствует. Не обходить лимит, не подменять зависимость.

## Изменения

- Две BA44 таблицы восстановлены из первого предоставленного архива Ziwago18_mesh_recovery_agent_20261206.zip. Хэши совпали с pinned SHA-256. Это реальные EWT-derived lexical assets, не синтетические placeholders; остальные portable deviations (в т.ч. два относительных пути) сохранены. Exact-source BA44 assets не гарантируют cross-platform runtime parity.
- В диагностическом `run_recovery.py`: явная передача torch (раньше функция tick_physiology искала отсутствующий глобальный torch), проверка исходных выходных файлов, строгие часы 1 ms/1 chemistry tick/1 cortex tick, fail-closed для отсутствующей event evidence, проверка полного набора target/decoder positions и согласованности event status, обязательная eventful content baseline C0, контроль R0, отдельное измерение endpoint вместо только накопленного среднего.
- В recovery-probes фиксируется доступная S004 subset RNG, затем восстанавливается native snapshot целиком; это НЕ гарантия common RNG всех внутренних генераторов. При training_active на C48 эксперимент блокируется, без скрытого переключения learning gates. Для полного recovery verdict требуется дополнительно доказать полноту learned-state inventory; прежний selected inventory для такого утверждения недостаточен. Положительный кандидат помечается CANDIDATE_EVENT_OBSERVED_SELECTED_INVENTORY, content/EOS раздельно. Никакой полезной речи пока не подтверждено.
- В production Python-дереве не изменён ни один файл относительно полученного portable bundle; исправлены только diagnostic runner и документы/манифесты, добавлены тесты и восстановлены точные пользовательские assets. Ни checkpoint, ни длительного обучения.

## Запуск (следующий единичный эксперимент, только после resource gate)

Из корня отдельной лаборатории, не поверх production:

```
python reports/speech/SPEECH-006R/test_diagnostic_contract.py
python reports/speech/SPEECH-006R/test_recovery_preflight.py
```

На Windows 55/40/40 и >=5.00 GB available, фактический cap >=2.00 GB; предпочтительно >=5.5 GB available. Проверить cap непосредственно перед запуском. На Linux учитывать реальный cgroup cap/current и host MemAvailable; при данной среде gate не пройден. Не использовать Windows limiter в Linux. Требуется настоящий совместимый PyTorch CPU и реальные зависимости из requirements-lab.txt. При отсутствии зависимости или ресурса остановиться; никаких повторных model jobs.

После успешного шлюза и проверки внешнего 120s wall watchdog использовать действующий Windows limiter с прежними ограничениями:

```
python tools/limited_run.py --ram-pct 55 --ram-free-pct 40 --cpu-pct 40 --log reports/speech/SPEECH-006R/review_run.log -- python reports/speech/SPEECH-006R/run_recovery.py --wall-budget-seconds 112 --output reports/speech/SPEECH-006R/review_run.jsonl
```

Output и парный targets JSONL должны быть новыми. Не использовать --allow-synthetic-assets. Единственный job, один seed, 48 попыток обучения и горизонты 0/16/64, 128 ms только при времени. При недостатке ресурсов не менять cap/physiology. Внутренний wall budget проверяется на границах; он не заменяет внешний watchdog. Сохранять частичные записи при остановке, не сохранять тензоры/checkpoint.

Передать только компактный отчёт, JSONL, logs, launch ledger и изменения harness (если потребовались). Не повторять упаковку полного source tree. При положительном сигнале сохранить статус кандидата, пока не проверены полный learned-state inventory, native trajectory/rollback и причинная роль RNG. Не начинать SPEECH-007 без результатов.
