# V3 — типизированный базис локального credit (отдельный кандидат, не включён в живой организм)

## Инженерная реализация
`typed_credit_basis.py` строит базисы не из внешних 64D признаков, а из подтверждённых физических read-векторов произвольной ограниченной размерности. FIT/CAL независимы по точной группе источников, источники привязаны к байтам, revision и SHA. Для каждого фактора допускаются лишь пары, различающиеся ровно одним наблюдаемым литеральным фактором. Значение извлекается из точных span, не из target ID или заданной автором правильной роли. Базис SVD обучается на нормированных FIT-разностях после исключения nuisance-базиса других факторов; CAL проверяет долю энергии контраста, преимущество над одинаковым по рангу случайным базисом и захват прочих факторов. Неподтверждённое, неизвестное, eventless состояние не преобразуется. Не более 8 направлений кандидата и 16 nuisance по умолчанию. На квалифицированном факторе предлагается (1-blend)×null(x)+blend×P_factor(null(x)), без увеличения нормы, и matched-norm/read и matched-rank/direction sham. Это направление для **обучающего write**, не вмешательство в свободный выбор токена. Отдельная абляция radial_margin_guard вычисляет допустимый gain гипотетического полного rank-one W write на старых TRAIN margins, не меняет W; гарантия только статическая, после guard равенство доз между arms надо перепроверять. 

10/10 тестов (0.079 s): точные span, независимая факторная геометрия, обе sham, физически перекрывающиеся/confounded axes, неизвестные категории, отказ при утечке групп, SHA, неизменность read и W, отдельная margin guard. Синтетические контрольные случаи подтверждают математику, не обучаемость организма.

## Архивный аудит фактических 516D read
Протокол до held-анализа: CREDIT_PREREGISTRATION.md. Проверено 48 физических first-position read, каждый 516D, полные native score receipts 50 257 токенов, исходный 64D input, исходные bytes/SHA, matching argmax; все 48 eventful. Blue06 seed3151 — 24 post-A panel (8 FIT,8 CAL,8 held; 1 FIT group,1 CAL group,2 held groups), exact retained piece 000, **не полная тренировка**. HMCE native mechanical seed3371 — 8 post-first panel на каждом stock/adaptive/sham (2 FIT,2 CAL,4 held; 1 FIT group,1 CAL group,2 held groups в каждом), exact terminal MECHANICAL_COMPLETE. 0 пропущенных read. Армы не объединялись. Факторы основаны только на буквальных наблюдениях; поля target/response/requested_role игнорируются при построении базиса.

|панель|фактор|FIT/CAL независимые пары|FIT остаточная энергия|CAL capture|CAL sham|held mean null norm / read norm|held mean factor norm / read norm|
|---|---|---:|---:|---:|---:|---:|---:|
|Blue06 off|identity_order|4/4|0.47689|0.002021|0.000987|0.93661|0.17407|
|Blue06 off|query_literal|4/4|0.49690|0.025338|0.001268|0.94069|0.20539|
|Blue06 off|identity_set, body_template|0/0|0|n/a|n/a|1|0|
|HMCE все 3 arms|все 7 факторов|0/0|0|n/a|n/a|1|0|

Blue06 read norm 2.000066–2.000224; HMCE 2.000835–2.000973. В Blue06 ранги candidate 1, но перенос FIT→CAL крайне слабый (0.2% и 2.5% контраста), не достигает ни .25 capture, ни +.10 sham advantage; одновременно не хватает независимых групп. Свободный residual norm большой, но это **не** доказательство специфичного обучаемого read. В HMCE механический панел слишком мал: его шаблоны, контекст, порядок и буквальные вопросы сцеплены, A/B признаки жёстко привязаны к идентичности. Нет ни одной допустимой одиночной пары для 7 факторов. Все 96 Blue06 и 252 HMCE held policy proposals на 3 control modes **abstain**; никаких write или нового native прогона V3 не было. 

Следующая квалификация: prospective crossed source panel минимум четыре независимых наборов идентичностей (2 FIT + 2 CAL), held другие наборы; источники с независимым изменением A/B, контекста при том же шаблоне, вопроса при той же истории, порядка/роли при том же составе, с многократными actual eventful read. Не подгонять rank, thresholds или роль по held. Перенос в writer только при causal equal-dose native сравнениях с stock, norm-sham, direction-sham, margin guard отдельно. До этого V3 остаётся выключенным. 

## Воспроизводимость
В каталоге этого пакета:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_typed_credit_basis.py 
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_credit_basis.py --repo ../../.. --out credit_archive_result.json
sha256sum -c CREDIT_SHA256SUMS
```
Доноры: blue06_phase_native/results/3151.part-000.jsonl.gz compressed SHA ff31bd47a420f31de53a40473c02c83b85f03c96425ce8c8965a2c4c43e36ef2 (2644 строки); blue_hmce_native/results/mechanical_3371.part-000.jsonl.gz compressed SHA cb127388eda193aa0e22fe64bb644c1809cc9d88507ac7bdafdefb6546a7b981 (191 строка); parser blue_hmce_native/source_panel.py SHA e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc. Полные SHA исходных файлов, каждого использованного read, source receipt, сводки CAL/held, abstentions: credit_archive_result.json. Initial failure log — ошибка переменной загрузчика, исправлена до успешного аудита; пороги и алгоритм не менялись.
