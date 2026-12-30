# V19a — фактический нативный causal probe первого CA3 cue (exposed4051)

После опубликованной независимой actual4057 (strict hidden acquisition, два disjoint cohorts) отдельно разрешён только механический тест exposed4051. Терминал V19A_MECHANISM_COMPLETE_EXACT_RESTORE, exit0, approval closed, no release. Точная историческая source-arm репродукция: 72 обычных урока, 720 физических ticks, 141/144 scored (48/48/45), exact исторические W и actual CA3 pole bytes, затем один фактический current owner. Все 64 чтения (8 train keys +8 заранее фиксированных held both форм ×4), exact own historical full score/decision и exact current raw restored owner/W/tick/side, оригинальный pristine restore. No test W writes, no external answer/trace substitution/foreign authority, pos>0 untouched.

| Native pos0 cue | Полный content+EOS | First winner changed | Median target margin shift | Actual code consumed |
|---|---:|---:|---:|---:|
| Own exact | 12/16 | 0 | 0 | 16/16 |
| Opposite role, same ref | **14/16** | 2 | +.02346 | 16/16 |
| Same role, other ref | 12/16 | 0 | −.08476 | 16/16 |
| Orthogonal sham | 12/16 | 0 | −.00208 | 16/16 |

64/64 eventful+естественный EOS. 128 actual full-vocabulary FP32 score arrays независимо подтверждены exact bytes и winner. Все реальные native apical_episode_code inputs совпадают с фактически возвращённым source cue, а native temporal output совпадает с actual presented/physical input; независимый full SLL read join. Три активных геометрических диагностических режима одинаковый угол .35 и норма, без любой подмены semantic ctx/row/trace. Median actual physical input cosine vs own .99163/.99135/.99115; Mesh near-identical .99999997/.99999998/.99999990, read cosine .99532/.99530/.99458. Геометрия различения физического ввода/обученного выражения не требует очевидного крупного Mesh vector separation.

### Причинная локализация
Два winner flips не две независимые идентичности: оба — одна Simon-recipient source key, train-1-1-recipient и новопарная held both-0-0-recipient (same native selected row). Pearl target margin −.01303→+.01874, native content+EOS восстановлен при same-ref opposite-role geometry; nonrole −.06270 и orthogonal −.01102 остаются rank2. Simon-sender, train и held оппозиционная роль, −.14992→−.05298 всё ещё rank2; nonrole −.24545 rank3, sham −.15610. То есть independent 8 role/ref keys: own6/8 → same-ref cross-role7/8, not 2 independent acquisitions. 

Same-role other-ref target margin падает 16/16 (8/8 distinct keys), median −.08476, не изменяя победителя на этом cohort. Opposite-role same-ref улучшает margin 10/16 (5/8 keys), median +.02346. Orthogonal 8/16 (4/8), median −.00208. Это контролируемое реальное свидетельство, что **идентичность знания имеет причинно полезную геометрическую компоненту между ролями**, а не доказательство чисто ролевого дефекта, не обучение role parser и не independent generalization эффективности. В 4051 исходная проблема одна identity Simon, а в 4057 другая role/ref конфигурация. Следующий шаг при новой серии — независимый новый cohort causal probe, проверка устойчивости с несколькими углами заранее фиксированными, но не настраивать на этих Simon результатах; основное обучение/retention остаётся отдельной научной задачей. 

Raw lossless gzip 74,146,899 bytes исходного JSONL: raw SHA e09d0a8575f35b80d61ac5d2425be15bea372afa06ae404ab8ff214a5d0d8284, gzip0537ffacd45b65a52588835e2662413d54b300e7adb80353a86d785a02d56357. Independent audit uses exact published historical4051 raw solely for output scoring/own baseline comparison, not for geometry routing. No independent full owner matrix snapshot replay. Воспроизведение исходного actual run V19A_EXPERIMENTAL_ENTRY_RU.md with --include-held. Audit:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v19a_actual.py results_v19a_actual/4051-role-probe.jsonl.gz --history "$WORKSPACE/lane1-ask-wave7-hidden-prep/raw-4051.jsonl" --out /tmp/4051-probe-audit.json

