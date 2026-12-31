# SYNARCH / Orange Wave19: M387–M388

Цель: `3ea81a6eae9116a4c6d0f4acabb262ebe5a83a19`; донор `19cc1945d2357ae1cd61e227ee6afb878c3773a4`. 11 новых/изменённых путей M387–388, 9 исходников Wave18 уже совпадают. Сохраняем исходные отчёты и результаты без изменений.

- M387: дополнительный холодный envelope v2 связывает FIT content pins с неизменным v1, требует независимых expected pins при restore. V1 остаётся совместимым; миграция требует всех подлинных FIT packet receipts.
- M388: отклонение повторного FIT под новым именем после одного или нескольких отзывов. Lineage требует внешний trusted history pin: не защищает от утраченной/сброшенной доверенной истории, не является атомарной дисковой транзакцией.
- Независимая репликация трёх панелей 512×128, 36 FIT: 1536/1536 qualified и cold read exact; 1536/1536 соседних field/receipt exact после двух repair; 3/3 переименованных cold FIT/support aliases и 3/3 исторических FIT aliases отклонены. Все поля, кроме измерений времени, совпали с донором. v1 11448 B, v2 14448 B; +3000 B, lineage 621 B после первого repair. Не заявляется улучшение вычисления или генерации.
- Исправлен TOCTOU: после prepare_repair соседний ContextBank может законно измениться до выдачи successor lineage. Теперь заверяется ровно исходный набор неизменённых owners и явно staged pins, иначе отказ. Некорректные вложенные tombstones дают ValueError, а не TypeError.
- 15/15 donor; 17/17 targeted guards; 51/51 isolated closure (39 source modules,40 test modules); без torch, ziwago, sklearn, benchmark imports в closure. Синтетический benchmark повторён целиком.

Не перенесено: 1027 исторических путей, уже существовавших на прежнем доноре (121 orange_context и 906 orange_hdc), не новые M387/388; отдельный архивный аудит этих поколений нужен перед массовым переносом. Никаких default/native/runtime/main изменений, реального корпуса или физической генерации на Wave19 Orange не выполнено. Следующий этап: связать authority lifecycle с общим ExperienceCore и проверять направленные отношения на независимом корпусе и физическом matched sham, не подменять semantic learning проверками хешей.


## Дополнительный донор 5c8961014 (M389–390)

11 новых путей, все включены. M389 отделяет predictive-only sign score от наблюдаемого факта; 12 перекрывающихся HAPT splits, 2009 measured signs, group exchangeability только предположение. Архивная арифметика: strict 1220/37 ошибок, majority 1962/173, calibrated margin 1085/32, Wilson 1097/34. Участник-разбиения с ошибкой margin 18/84, Wilson 19/84, выше nominal .2; итог не population guarantee. M390 cumulative raw-content guard: 3/3 legacy false promotions предотвращены; 3/3 retired aliases refused after restore; 90/90 unaffected, 108/108 exact restored и 108/108 stale refused. HAPT dataset локально отсутствует; это независимая арифметика archival JSON, не воспроизведение сырого HAPT.

Исправлен публичный bypass predictive lease: удаление `_sealed` позволяло переписать границы при неизменном pin. Теперь deletion отказан; verify также требует строгие типы sign/admitted/score/execution_permitted. Совместные targeted 27/27, включая дополнительный regression (донор M389–390 9/9). Не объединяем прогноз с фактической властью, не активируем native/runtime/default. M389 ещё не подключён к историческому M390 raw-pin firewall; отзыв FIT и CAL во всех жизненных циклах требует отдельного owner-level gate.
