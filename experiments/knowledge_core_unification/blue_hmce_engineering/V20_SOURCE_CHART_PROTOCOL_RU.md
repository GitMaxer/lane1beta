# V20 — стабильная идентичность + адаптивная общая ролевая ось (HMCE×UKC)

**Статус:** компонент 6/6, preflight без owner пройден; воспроизведение на фактических ранее архивированных native q — отдельно от нового нативного эксперимента. Не готово для default/main. Seed 4057 и corpus ранее наблюдались; это объяснительный тест механизма, не третья независимая репликация эффективности.

## Конструкция

- 64D существующий сенсорный интерфейс сохраняется. Стабильные детерминированные sign-anchor для 4 известных референсов; QR строит базис 4D их общего span. Ролевая ось лежит в дополнении span (ортогональность < 1e-10). Каждое направление ровно `sqrt(.75)*identity ± sqrt(.25)*role`. Сама идентичность не изменяется при смене роли; обе роли имеют cosine 0.5. Это структурная, а не семантическая гарантия.
- Обучаемый мост: из первых реальные pre-cleanup 64D q для каждого **нативного TRAIN preparation ordinal** строятся нормализованные средние отдельно для `ref×role`. Разность sender−recipient усредняется только по наблюдённым парным идентичностям; удаляется identity span, ограниченная смесь с фиксированной исходной осью (.25) сохраняет стабильную систему координат. Повторный cleanup того же preparation не меняет статистику. Нет обучения на held/unknown, нет доступа к метке, токену ответа, scores, позиции/фазе или нативному W.
- `factorized_fixed` ведёт ту же статистику, но использует исходную ось; `factorized_deranged` использует биекцию наблюдений: rotate ref, swap roles на чередующихся референсах. При запросе реальная source key остаётся неизменной во всех трёх руках. Сопоставимы число элементов статистики, количество наблюдений, операции и действительная величина/норма 64D сенсорного воздействия. Raw q в замкнутом нативном обучении может расходиться между руками; равные статистические бюджеты не означают побайтово одинаковую статистику. 
- Transport на **реальном** q в касательной к его направлению, угол .35 rad и сохранение нормы в допуске 2e−6. Неизвестный ref: неизменный q, без собственного anchor и без foreign native row; прежние source/common контролы применяют свои угловые сдвиги даже unknown, поэтому отрицательные unknown панели не являются angle-matched для V20. Неизвестный TRAIN/внешний source отказ, нет fallback. При вырожденном сдвиге отказ с точным rollback; chart state hash включает basis/anchors/role/statistics/counts.
- Граница: supplied literal grammar и заранее фиксированный roster — **не самостоятельное изучение ролей или идентичностей**. Только мост по observed native sensory vectors адаптивен; нет здесь нового A/B continuous/categorical full atlas. Нет core patch, дополнительных физических тактов, внешней генерации или декодера.

## Отделённый опыт: реальный исторический q, без нового организма

Полный actual raw 4057 SHA `c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b` и три gzip части сверены; из старой native source-cue руки извлечены строгие первые source_transport на каждое из 72 реальных TRAIN preparations (ровно 9 на каждый `ref×role`), 32 actual post q (24 held). Фит только TRAIN; held chart digest неизменен. V2 после atomicity/digest/duplicate hardening повторил exact geometry tables v1. На строго одних и тех же 24 held q, median cosine:

| Геометрия | same ref + same role | same ref + opposite role | other ref + same role | other ref + opposite role |
|---|---:|---:|---:|---:|
| actual historical q | .8206 | .7623 | .8342 | .7002 |
| source cue | .8435 | .6862 | .7366 | .6254 |
| common sham | .8226 | .7635 | .8443 | .7073 |
| factorized fixed | .8466 | .7126 | .7752 | .5480 |
| factorized adaptive | .8505 | .6679 | .7791 | .5087 |
| factorized deranged | .8472 | .7116 | .7792 | .5511 |

У адаптивной оси observed role cosine to original .95296 (deranged .94533), все 4 identity pairs наблюдались. Улучшение separability в отрыве от организма на exposed прежнем q *не* улучшение нативного обучения, не свидетельство знания; same-role другие ref остаются сильнее похожими относительно source-cue, tradeoff. Численные пороги заранее не подбирались по held. Эти результаты только мотивируют неизменённый prospective причинный тест.

## Prospective реальный протокол (не выполнен до отдельного слота)

Same pristine live owner + RNG + actual W restore между пятью руками: `source_cue`, `common_cue_sham`, `factorized_fixed`, `factorized_adaptive`, `factorized_deranged` — **нет stock/key-only same-run**; их предыдущие результаты — отдельная историческая точка. Exact exposed 4057 source corpus, независимый source parser BPE witness, 8 train/24 held, 2 negatives, hidden badge отсутствует в raw/BPE, 72 урока (720 physical ticks)/arm, full-vocabulary natural generation 2 slots with learned EOS. 0–1 дополнительные recovery windows только stock donor, неизменная политика. Фактический selected row/apical context, train W deltas, полные scores, physical traces и exact whole owner restore — donor receipt. No adaptation over held, source chart counts exactly 72 and 9 each cell.

Успех механизма: adaptive dose≤5% от каждой контрольной руки; на каждом held stratum ≥1 genuinely newly acquired both-role pair, aggregate strict better held exact **и** newly acquired pairs vs 4 контроли. Actual same-owner restoration обязательно; independent structural raw audit required. Если проходит, только новая проверка на свежих seed и независимых источниках может обосновать generalization. Если fails, сохраняем отрицательную причинную локализацию и не делаем release. Не меняем .25/.75/angle после результата. При невозможности ресурсов — закрытый отказ/partial, не заменяем smaller workload.

Запуск: `bash launch_source_chart_v20.sh --verify-only` безопасен, owner=false. Только при явном root slot и не более 4 одновременных native owners, exact donor memory guard before/after imports ≥5033165 KiB, active ≥1572864 KiB, RSS ≤2936012 KiB, deadline guard <3600s, raw ≤768 MiB; `timeout 3620s bash launch_source_chart_v20.sh --out NEW_EXCLUSIVE_PATH.jsonl`. Без CUDA заявлений. Сохранять packed raw, SHA, independent audit. Main/shared остаются неизменными.
