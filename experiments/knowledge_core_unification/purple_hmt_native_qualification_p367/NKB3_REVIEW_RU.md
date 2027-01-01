# NKB3 — независимая двухлинейная квалификация текущих исходников

**Область:** новый отдельный исследовательский кандидат, не production, не изменение старой Wave42 qualification и не разрешение на native activation. Источники `historical` (233 файла, `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`) и `3cc645e23753860629d31004186017ea1bd9859e` (260 файлов, `962bc6c956a7f72d25c665b2229df1174fdc519860b8e6269ba96ea76beb2029`). Ранее HMT12 точно квалифицирован отдельным manifest; исторические source helpers, HMT7/HMT12 JSON и их генераторы не изменяются.

## Проверенный delta

Все 24 изменения HMT12 повторно в точном виде (22 добавленных Python-модуля, opt-in SDR и `IntegratedOrganism.present`). Дополнительно к HMT12 пять новых NKB-модулей, `Flat` и `MoE`. У `Flat` добавлен явно вызываемый метод `native_knowledge_session` и контекст `knowledge_window` в существующей точке декодирования; у MoE меняется только выражение `x_ff`, обёрнутое `local_afferent`. Структурный AST после исключения только этих точно закреплённых opt-in путей совпадает с историческим. Без сессии проверены фактическое тождество объекта входного тензора и null window. Это **не** квалификация нового активного NKB пути.

`NKB3_SOURCE_REVIEW.json` связывает полный пакет, все 31 Python delta, прежние 148 consumer-файлов, 31 Mesh-файл и 7 helper-файлов. Проверка требует точный прежний HMT12 manifest; четыре старых pin-marker меняются только в новой временной копии. Новый Mesh namespace `zano_research_nkb3_candidate` требует точный новый пакет при импорте и сохраняет исходные по-вызовные guards. Ничего не переписывается в оригинальном HMT12/Wave42 checkout. Файлы текущего исследовательского harness в `NKB3_CANDIDATE_OUTPUTS.json` закреплены отдельным SHA. Независимый verifier требует точное содержимое обеих линий и 5 preflight refusals: изменённый native source, consumer, новый manifest, старый HMT12 manifest, неверный исторический источник. Изменение уже сформированного native package также должно привести к отказу при импорте. Новая копия обязана точно воспроизводить закреплённый manifest.

## Реальные CPU результаты

| Показатель | Историческая линия | NKB3 линия |
|---|---:|---:|
| Пять старых семейств Blue/Purple, `unittest` | 32/32 | 32/32 |
| Mesh dynamics endpoint runs | 18 | 18 |
| Frame-parity ticks | 768 | 768 |
| Mesh settlement | 3×128 | 3×128 |
| Active runtime hooks / skipped physical ticks | 0 / 0 | 0 / 0 |

Все фактические не-временные поля Mesh совпали; отдельно сверены старый и новый `moe_cortex.py` qualification SHA (`e9be382b…` и `9f54073d…`). Сохранены точные decoder frames, no-capture no-update, wrong-clock/repeat rejections. Пять preflight и один import-time отказов подтверждены; точный output-manifest и no-session identity подтверждены. Время/скорость не используются как свидетельство эквивалентности. Архив raw результатов и компактное проверенное резюме приложены. Эти результаты не доказывают языковую эффективность, CUDA, допуск изменённого runtime в старый Wave42 пакет либо активный NKB.

## Воспроизведение

В текущем checkout с этим research-harness и текущим 260-файловым native пакетом; `$HIST` — отдельный checkout с точной старой 233-файловой native линией (например `e21f0cb24a883749340c5f1c8e00e31f7bf3786c`). Зависимости CPU `torch` и `.[dev]`; один поток, без изменения исходников:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P=experiments.knowledge_core_unification.purple_hmt_native_qualification_p367
python -m "$P.reproduce_nkb3_review" --historical "$HIST" --current "$PWD" --out /tmp/nkb3-actual.json
python -m "$P.verify_nkb3_review" --historical "$HIST" --current "$PWD" --results /tmp/nkb3-actual.json --out /tmp/nkb3-checked.json
```

Старый HMT12 candidate по-прежнему должен отказывать на 260-файловом runtime; новый detached review является отдельной линией. Не заменять им историческое разрешение и не объявлять текущий production gate зелёным только из-за этого research результата.
