# P110 — совместный typed source frame: независимые грамматическая роль и scope

Соединяет P108 (зафиксированный role-context operator, 512D HV, три
исходных seed и frozen calibration parameters) и P109 (источником
пополняемая scope M). Не требуется менять при приобретении scope
роль или geometry Θ. Результат несёт отдельные role candidate,
scope candidate, scores, обоих Θ pins и name/scope M digests.
Ни один канал не является factual authority; execution_permitted=false
даже при уверенном role или scope. При отсутствии scope cue —
unknown, не «внешний факт». Это opt-in experimental source frame,
не новая автоматическая запись HKB, не нативный parser или readout.

В M добавлены независимые пары внешне типизированных исходных
наблюдений для dream/fiction/reported contexts, ни одной held
sentence или answer token. На exposed P108 dream subtype, все 36/36
грамматических role candidates сохранены, scope неизвестен до
обучения 36/36 → candidate imagined 36/36 после. Не изменили
остальные 576/576 role statuses/scores: сравнение точное.
Это не «исправление» всех ошибок P108; исходная role модель
остаётся NO-GO, неизвестные scope/agency не квалифицированы.

Отдельно 144/144 новых авторских BPE clauses (fiction/reported,
новые глагол и контекст), scope unknown до, правильный scope
candidate после пополнения M; все 144 role outputs неизменны
(не утверждается их правильность). Те же Θ и role parameters,
scope M digest меняется. Результат изолированного точного
marker addressing, не свободное семантическое понимание неизвестных
форм. Нет выдачи candidate за observed fact. 1/1 unit test,
все 3 seed panels reproducible.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_scope_frame_p110.test_source_frame
python -m experiments.knowledge_core_unification.purple_vsa2_scope_frame_p110.run /path/to/sha_verified_gpt2_assets
```

Дальше нужны независимые натуральные source-qualified scope witness,
контекстные перефразировки, composition, а также реальные switch/binding
на физическом пути, прежде чем считать source frame готовым к HKB/MESH.
