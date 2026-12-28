# Lane 1 · Возврат к главному предмету

**На исходной панели результат вырос с 50/120 у A до 96/120 у B
и 98/120 у F.** На восьми новых вопросах с `which` на двух seed
получено **16/16 у F против 10/16 у B**. Новые вопросы подсчитаны
отдельно. Два запуска повторяют одни и те же фразы.

A — `reciprocal`, B — `signed`, F — `signed_resume`. На прежней панели
F сохранил все 50 верных ролевых ответов A и исправил 48 ошибок.
Зачёт требует ровно двух самостоятельных решений `[правильный цвет, EOS]`.

| Серия, оба seed | A | B | F |
|---|---:|---:|---:|
| Исходное отрицание | 0/8 | 8/8 | 8/8 |
| Исходная вложенность | 0/8 | 8/8 | 8/8 |
| Исключение из двух вариантов | 0/8 | 8/8 | 8/8 |
| Оборот с which | 4/8 | 6/8 | 8/8 |
| Отрицание внутри и снаружи | 4/8 | 8/8 | 8/8 |
| Два уровня вложения | 4/8 | 8/8 | 8/8 |
| Идиома anything but | 0/8 | 0/8 | 0/8 |
| Все десять серий на знак и вложенность | 24/80 | 70/80 | 72/80 |
| **Вся ролевая панель** | **50/120** | **96/120** | **98/120** |
| Лексическая проверка | 6/8 | 6/8 | 6/8 |
| **Дополнительные сцены с which** | Нет замера | **10/16** | **16/16** |

В F остались 22 ролевые ошибки. На `anything but` получено четыре
ошибочных `green` и четыре `yellow`. Свойство за девятой задержкой дало
восемь пустых ответов. На палитре `orange/purple` только два верных
`purple` и шесть пустых ответов. Штатный режим `native` не менялся.

![Сравнение на seed 71](seed71/compare.svg)

![Сравнение на seed 83](seed83/compare.svg)

## Как работает возврат

Во фразе `The ticket is near a jacket, which is yellow, and is itself green`
прежний B правильно направляет жёлтый к куртке. После запятой стек
возвращал только признак «нет локального владельца». Слово `which`
входит в содержательный поток и перед `is` получает высокий балл.
Поэтому обратное чтение снаружи теряло билет. У B на четырёх вопросах
о билете выбранная задержка пустая даже в двух случаях с верным словом.

[Режим F](../../../../ziwago/cognition/language/signed.py)
сохраняет индекс последнего главного носителя, у которого оценка
контекста h достигла 0,90. При закрытии оборота восстанавливаются
этот индекс и знак. При новом предмете или в конце предложения
адрес сбрасывается. Оси, матрица W, порог поддержки и набор операторов
остались прежними. Для вопроса о билете F выбирает задержку 6, о куртке — 2.
На дополнительных вопросах о зеркале и стуле задержки составляют
7 и 3. Сырые оценки вплоть до двунаправленного чтения проверяются
на равенство с B.

Отдельный режим задаётся параметром `query_preparation_mode="signed_resume"`.
Для него используются те же `core.multiscale_basis` и `core.reciprocal_context`,
что и в [первом опыте](../README.md). Режим по умолчанию остаётся `native`.

## Что именно сравнивалось

После просмотра первичных результатов B я выбрал механизм возврата
и составил два дополнительных описания. Исходная серия с `which` теперь
служит регрессионной проверкой. Два новых описания не входили в первый
опыт, но близки к его шаблонам. В каждом проверены оба предмета и обе
перестановки. Два seed повторяют тексты. Результат ограничен этими
английскими конструкциями с однотокенными именами.

- `The bottle is beside a bag, which is yellow, but is itself green.`
- `The mirror is beside a chair, which is not green but yellow, and is not yellow but green.`

В дополнительном запуске F прошёл 64 прежних и восемь новых вопросов
на seed. Для B заново запущены четыре вопроса о билете и куртке плюс
все восемь новых. Повторные записи B совпали с первым опытом по всем
полям. По остальным вопросам A и B берутся из опубликованного первого
опыта. Для новых вопросов A не измерялся. Дополнительные режимы
не включают переобучение. Исходные состояния и W проверены по отпечаткам.

У B на новых сценах все восемь вопросов о вложенном предмете прошли.
На вопросах о главном предмете он не нашёл позицию ни разу, но дважды
назвал правильное слово. Ошибочные выходы B на seed 71 — два пустых
текста и `yellow`, на seed 83 — два пустых текста и `green`.

## Проверка обоих опытов

| Seed | Свежие ответы B и F | Записи генерации | Сводка | Сравнение |
|---|---|---|---|---|
| 71 | [answers.csv](seed71/answers.csv) | [trace.jsonl](seed71/trace.jsonl) | [summary.json](seed71/summary.json) | [compare.svg](seed71/compare.svg) |
| 83 | [answers.csv](seed83/answers.csv) | [trace.jsonl](seed83/trace.jsonl) | [summary.json](seed83/summary.json) | [compare.svg](seed83/compare.svg) |

[Аудитор](../../../../tools/probes/audit_resume.py) принимает только точные
SHA-256 двух [первоначальных трасс](https://github.com/GitMaxer/lane1beta/tree/80892ca19da6b47e1a7391e432698af93734ab3c/reports/research/signed_binding).
Для них он пересчитывает таблицы и проверяет решения. Для новых
запусков он также сверяет исходники с текущей ревизией. Быстрая
проверка выполняется из корня репозитория с LF на Python 3.11+.

```bash
python tools/probes/audit_resume.py
```

С зависимостями проекта и [подготовленными BPE](../../successor_trace/README.md#повторный-запуск)
можно дополнительно восстановить сенсорные векторы и все вклады ядра.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/limited_run.py --linux-single-process \
  --ram-pct 45 --ram-free-pct 55 --cpu-pct 25 -- \
  python tools/probes/audit_resume.py --assets "$ASSETS"
```

[Повтор генерации](../../../../tools/probes/resume_ab.py) на Linux
последовательно записывает новые каталоги. Для повторения первичного
опыта с прежними отпечатками ядра используйте ревизию `80892ca`.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=$(mktemp -d)
for seed in 71 83
do
  python tools/limited_run.py --linux-single-process \
    --ram-pct 45 --ram-free-pct 55 --cpu-pct 25 -- \
    python tools/probes/resume_ab.py --seed "$seed" --assets "$ASSETS" --out "$OUT/seed$seed"
  python tools/probes/audit_resume.py --write "$OUT/seed$seed"
  diff -u "reports/research/signed_binding/resume/seed$seed/answers.csv" "$OUT/seed$seed/answers.csv"
done
```

Оба этапа вместе дали 504 свободных ответа, 1 960 физических тиков.
При независимом пересчёте проверены 2 048 прямых прогнозов, 608 обратных
оценок и 948 знаковых вкладов. Тематический набор прошёл 168 тестов,
три пропущены из-за отсутствующего исторического V7 runner.
Полный CI и GPU не запускались.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs \
  tests/test_signed.py tests/test_signed_audit.py \
  tests/test_reciprocal.py tests/test_reciprocal_audit.py \
  tests/test_multiscale.py tests/test_multiscale_audit.py \
  tests/test_successor_trace.py tests/test_successor_audit.py tests/test_limited_run.py \
  tests/test_native_full_vocab_retention_probe.py tests/test_v7_query_preparation.py \
  tests/test_coincidence_sll.py tests/test_role_product.py tests/test_role_query_parity.py \
  tests/test_signed_resume.py
```
