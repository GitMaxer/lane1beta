# V17b — фактический нативный пилот (CPU, seed3719)

Терминал SAFE_MECHANISM_PILOT_COMPLETE, exit0, 122.937s; точное восстановление исходного raw owner по встроенному строгому gate. Нового A-acquisition или фазового эффекта НЕ заявлено. Факторный режим не запущен.

- Два предварительно заданных source TRAIN из независимых групп, 4 обычные teacher-позиции, 20 физических ticks. 4/4 событийны, actual stock error/read неизменны, exact actual W-after совпадает с rounded сертификатом обычного writer. 2 настоящих native CA3 writer rows с source cue→physical teacher→native W→CA3 receipt связью.
- V18 dry-run квалифицировал 4/4 локальных проектов при cap 0.65 от **текущего предсказания** stock, underfill 1.0267e-6–1.2457e-6, проект не был применён. Реальные дозы stock 0.2937258184/0.2972266078/0.3025889993/0.3125929832. Это не независимая калибровка и не path-matched активный контрфакт.
- 4 свободных нативных полновокабулярных чтения, 24 физических ticks; 2/2 собственных eligible source rows, 2/2 известных новых комбинаций rowless без чужого apical context. Все 4 событийны, **все сразу EOS**, content+EOS 0/4. Механический результат, не эффект обучения.
- 4/4 неизвестных source-admission preflight отказаны без изменения точного owner; вызван непосредственно метод admission _source, это **НЕ end-to-end прохождение native preparation/cleanup** и не доказательство отсутствия галлюцинации при обычной свободной генерации. Не интерпретировать буквально счётчик нулевого cleanup как измеренный runtime hook.
- Независимая offline-проверка 24 точных FP32 payload (20 teacher read/scores/errors, 4 free score), native softmax error реконструирован byte-exact из фактических полных score bytes, winner независимо определён из всех 50,257 значений. Совпадение source/slot/cue/physical receipt на 4/4. Внешний аудит проверяет raw terminal и writer certificate/hashes, а не воспроизводит полную историю W из отсутствующих исходных матриц.
- Никакой активной phase/slack модификации, обучения B, выхода в production. Отдельная A96 acquisition/dryrun ветка V17b ещё не запускалась.

Raw gzip хранит все 5,702,468 исходных байт, lossless:
raw SHA256 7e685b4959c5a20e11bb146b5a1a30ba9aac97692928baffcd16d630bc151f36; gzip SHA256 5d1027eb2127f262801753304cbdbd1f1025be5239652aaa3bf2947e9072b23e. Запуск по frozen V17B_SAFE_MECHANISM_PROTOCOL_RU.md, seed3719, 1200s guard. Независимый аудит:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v17b_actual.py results_v17b_actual/3719-pilot.jsonl.gz --out /tmp/3719-v17b-audit.json
