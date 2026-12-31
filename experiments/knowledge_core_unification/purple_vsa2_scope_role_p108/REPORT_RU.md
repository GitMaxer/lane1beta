# P108 — роль/смысловой scope против одной геометрии упоминаний

Wave15A actual input-only tests: пассивные конструкции давали ложный
допуск, общий role swap NO-GO. P103 structural role swap переносил
порядок, но не смысл. Эта итерация — новый независимый **авторский
англоязычный BPE-only** корпус, а не Flat / нативный эксперимент.
Официальные GPT-2 assets с [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/main)
проверены по тем же SHA, что P89/Wave15A. ASCII реализация BPE
с исходным ведущим пробелом совпала по всем 75 P89 actual input
token sequences. Нет загрузки нативных весов, скрытого ответа,
full-vocab logits или физических тиков.

Fit: 96 направленных ролей + 60 unknown; calibration: 36 + 30;
test: 120 + 84. Новые группы имён и глаголы/шаблоны не пересекаются
между split. На входе две candidate identity spans из явно
предоставленного name-only M (отдельные lexical anchors без роли),
не назначенная агентность. Признаки исключают имя, используют
позиционные контекстные BPE features. Сравнение HV role/context
binding и равномерного signed lexical hash (одинаковая ширина);
дополнительно exact sparse feature baseline (словник только из fit).
Ridge fit, confidence/margin калибруются только на calibration
с условием 0 wrong/false unknown; отдельный follow-up проверил
novelty threshold по ближайшему fit geometry.

## Результат и граница

18 HD/hash панелей (3 seeds × 64/256/512), exact sparse отдельно.
Raw M без held names все 204/204 test prompts отказаны во всех панелях.
Добавление независимых name-only anchors при фиксированных
операторах открывает возможность распознавания, calibration
при этом сохраняется во всех панелях; это candidate lexical
acquisition, **не приобретение смысла/факта**.

- Первичный HD: ширина 64/256/512 не решает задачу scope.
  Значительная доля held positives отказывается; в 64D seed 9887
  36 неверных ориентаций. Один осторожный 64D HD seed: 12/120
  правильных, 0 ложных unknown, но calibration coverage 0/36.
- Follow-up novelty: 64D hash seed 9883 даёт только 12/120 correct,
  0 wrong/unknown false; остальные модели не квалифицированы.
  Например 512D HV 9887: 72/120 correct, 48 отказов,
  12 ложных допусков из 84 unknown; exact sparse 84/120,
  36 отказов, 12 ложных допусков. Ширина и распределённость сами
  по себе не выигрывают. 3/3 unit tests.
- Источник ошибок отдельно выделен по шаблонам. Во всех панелях,
  кроме сильно отказавшей 64D hash, ложный допуск у 12/12
  **«... was called by ... in a dream»**. Два панеля также
  ошибочно допускают symmetric and. У dream конструкции сама
  грамматическая ориентация может быть правильно определена;
  ошибка состоит в допуске к **внешне утверждённому смысловому
  scope**, а не обязательно перестановке агента. Поэтому
  отдельные orientation, context/scope, evidence и factual lane
  необходимы. 12 случаев с третьим именем корректно
  не имеют двух однозначных span candidates.

NO-GO по заранее установленным воротам. Не активировать оператор
в организме. Перспективно отдельно учить роль, scope и epistemic
authority, позволять новому свидетельству изменять знание scope
при замороженном геометрическом операторе; при отсутствии
свидетельства нельзя выдавать кандидат за внешний факт.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest -v experiments.knowledge_core_unification.purple_vsa2_scope_role_p108.test_scope
python -m experiments.knowledge_core_unification.purple_vsa2_scope_role_p108.run /path/to/sha_verified_gpt2_assets /path/to/P89_core_native_receipts.zip
```

Первый результат повторяется с `--initial`; его JSON воспроизведён
byte-for-byte после добавления нового режима. В git только код,
aggregate results, no private P89 archive, no model assets.
