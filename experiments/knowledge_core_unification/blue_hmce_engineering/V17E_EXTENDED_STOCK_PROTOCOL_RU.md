# V17e — фиксированное ordinary-stock продолжение A96→A192→A288

В фактическом завершённом V17d seed3719 ordinary A96 дала A12/24 exact, хотя natural EOS24/24 и все первые ответы событийны. Не менять V17d отрицательный терминал. В A96 оба скрытых свойства R22/pink и R24/silver не выражаются во всех 6 контекстах (две роли, train/held grammar). Они не отсутствуют в native full scores: rank2, margin соответственно −.811…−.396 и −.198…−.027. R20/amber и R26/gold всегда правильны; gold победил все 12 неправильных случаев. Есть основание проверить, разрешает ли дополнительная обычная симметричная экспозиция этот угол разделения знания, а не изменять геометрию по held ошибкам.

- Ровно тот же **exposed** seed3719, исходный первый A96 schedule без изменений. Не независимая репликация эффективности; ни нового seed, ни оптимизации labels/roles, ни выбора известных удачных примеров. Exact 9 waves ×32, каждый из 16 train источников ровно два раза в каждой волне, 18× за 288. Фиксированный порядок i+3w+5j modulo16 аналогичен V17d. Checkpoints 96/192/288, native cap drain остаётся V17d обычным пассивным. 
- До дополнительной экспозиции A96 должно повторить все 24 известных источника предыдущего actual V17d: exact full score SHA обеих решений, actual first/EOS/физические ticks, текущие W bytes и actual selected source pole pre/post digest, exact результат. Исторический cross-process raw owner digest не объявляется переносимым. Несовпадение любого источника — separate отрицательный терминал, не продолжаем обучение по другому состоянию.
- Если A96 reproduced, продолжаем строго тот же live native owner до A192, и при недостаточности до A288. Held panel только наблюдение naturally restored, без использования в writer/распределении занятий. Единственное gate прекращения ранних A-волн — A24/24 exact learned natural EOS, потом тот же V17d position guard/known rowless/unknown native refusal/P18 immutable stock B4 repeated/V18 virtual dry-run (без активации). Если все 288 не достигают gate, B не запускается. Не приближать требования, не активировать phase, не заменять W или source authority. Raw current within-run snapshot gate по V17d не нормализуется.
- Сохранены V17d physical ticks capture, все source and full score receipts, guard 2400s, cap memory прежний. Результат исключительно исследование обычной продолжительности обучения и, при strict A, stock repeat механизма. Время оценочно 15–25min CPU; resource failure сохранить как partial, не продолжать вне guard.

2/2 теста: фиксированные 288 уроков и точная первая A96; фактический архив 24 источников сравнивается с собой без потери, изменённый один committed SHA выявляется 23/24. Preflight 54 source/archive pins, 76 источников, фиксированные 96/192/288, no owner.

Запуск только по назначению isolated owner slot:

    ROOT="$PWD"
    E="$ROOT/experiments/knowledge_core_unification/blue_hmce_engineering"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" "$E/run_extended_stock_v17e.py" --repo "$ROOT" --assets /tmp/lane1-ask-assets --donor "$WORKSPACE/lane1-ask-wave5-prep/phase" --verify-only

Native: заменить --verify-only на --run-mechanism-only --out "$FRESH_RECEIPT.gz" --seconds 2400. Seed не выбирается. V17d untouched.
