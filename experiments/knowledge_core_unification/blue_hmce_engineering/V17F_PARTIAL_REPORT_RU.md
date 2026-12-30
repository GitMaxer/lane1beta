# V17f — actual partial A192→B96, внешнее отключение executor

Фактический exposed seed3719. Сессия91611 потеряла transport; raw некоторое время продолжал расти, затем остановился. Проверки UTC06:42:46 и06:43:28: одинаковые размер77,866,762 bytes/mtime UTC06:41:26.179, gzip unexpected EOF. **Нет native terminal, нет подтверждённого финального owner restore.** Это infrastructure partial, не scientific terminal и не повод подбирать другой seed. 

Сохранены два точных compressed prefix parts, при concatenation SHA256 2cf193db443680265569a8045fe85c9efe9e24398ede1556a9ff0f19172f15a4. Gzip stream без trailer/EOF; независимое zlib stream восстановление даёт ровно 202,753,515 bytes / 6774 complete JSONL lines (нулевой недописанный line tail), SHA256 9d45f9a4c58894c52caa14a14447fe75dc778f39579416d56a3273c5e577a218. Последняя complete строка relation_read, терминал отсутствует и не будет добавлен. 

### Фактически завершённые стадии
- Exact historical A96 и A192 по 24/24 source-instance, full score, observed physical per-tick input/Mesh/spikes, source pole/W/decisions. Исходный A0/24, A96 12/24, A192 24/24 genuine correct+natural EOS.
- Actual A192 position guard и current snapshot B pre. Полный B-before48 known: 0/48 correct, 48/48 eventful first + natural EOS (wrong content). 
- Все девять обычных train waves завершены: 192 A lessons/1920 ticks/325 scored384, 96 B lessons/960 ticks/99 scored192 (33/40/26); actual source writer288/288, 2880 physical train ticks captured without gap. Не active phase.
- Terminal A-after-B96 чтение успело дать лишь первые 11/24 исходных TRAIN instances: exact1/11, eventful first11/11, first content4/11, immediate EOS5/11, eventless second4/11, natural EOS7/11; 93 physical ticks. Остальные13 A и все B96 post НЕ наблюдались. Эти конкретные ошибки реальны, но выборка прервана в последовательном порядке; **не утверждаем полный A retention или B acquisition**, не зачисляем missing как отказ/успех.
- Auditor независимо проверил253 full score arrays и все complete 131 free panel (A-pristine24, A96 24, A192 24, B-before48, partial old A11). No post B free result. 

### Infrastructure-only replay
Проспективно один повтор **того же frozen V17f** source/seed/ordinary A192→B96/2400s guard, новый уникальный raw output; никаких поправок на наблюдавшиеся 11 A, no alternate seed, no phase, no adjusted tick/dose. Раньше повторно вычисляем целиком exposed A192 и B96, strict historical exact A96/A192 free physical/W gate, B-before48 full, A24+B48 fixed final terminal. Нельзя продолжить из обрывка raw JSONL или считать historical owner portable. Даже если отдельный будущий экспорт raw current B96 snapshot проверен mechanically, загрузка между owner требует отдельной квалификации и не используется как обход guard.

Audit exact prefix:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v17f_partial.py results_v17f_partial/*.part-* --history results_v17e_actual/3719-A288.jsonl.gz --out /tmp/3719-v17f-partial.json

