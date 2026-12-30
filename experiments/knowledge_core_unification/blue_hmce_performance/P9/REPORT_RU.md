# P9 — единый исполняемый native qualification gate

Самостоятельный воспроизводимый scorecard для реальных G5b/P6, G6/P7, G10b, Ask3739. Потребляет frozen audit receipts (P6/P7 per-source compact, G10/Ask actual full raw stream + audit). Не запускает organism, не дублирует raw; отдельные receipt_index.json и scorecard.json — компактные нормализованные исходы с ключами actual source, а не новые вычисления модели. Все source/receipt SHA заморожены. Реализованы отдельные состояния PASS/FAIL/MISSING, отсутствие данных не превращается в успех. Любые cross-study/phase/hardware/owner различия — INCOMPARABLE, без усреднения score или эффекта. Полная схема подключения G12/G14 — SCHEMA.md.

## Проверка на существующих real native данных

| Сравнение | Actual outcome | Строгий итог |
|---|---|---|
| G5b keyed vs stock и coverage-matched route-sham | held11/28 vs12/28 и12/28; роль/keyed0/22, sham1/22; query0/22 vs sham2/22 | NOT_QUALIFIED |
| G5b global/combined vs controls | held12/28 и12/28, stock12/28, no joint role/query gain | NOT_QUALIFIED |
| G6 zero geometry vs stock/sham | 11/20 все, роль/query0/8 все | NOT_QUALIFIED |
| G6 stage3 geometry vs stock/sham | total13/28 vs13/28/11/28; paired role1/14 vs0/14/3/14 | NOT_QUALIFIED |
| G10b typed replay vs controls | actual matched 96 SWR updates; native output0/16 vs no-replay6/16; sham0/16 | NOT_QUALIFIED |
| G10b no-replay typed | 6/16 равно no-replay native, отсутствует подходящий sham | NOT_QUALIFIED |
| Ask3739 adaptive vs stock/sham | held1/8 vs0/8/2/8, role both0/12 все; actual scored и W dose различаются | NOT_QUALIFIED |

В G5b keyed/route sham равен actual source eligibility на48/48 и actual native train position/tick/scored/W **вместе с auxiliary encoder/mesh/temporal dose**. Это сильный отрицательный matched контроль: semantic key не превосходит дерранжировку даже при одинаковом измеренном бюджете. Global vs combined sham имеет разные keyed/unkeyed eligibility, так что не считает этот контроль эквивалентным. В G10b matched native duplicate/typed/rotated actual SWR dose per-write квалифицирован по pinned tolerance, суммарный тоже совпадает в пределах строгого допуска; все 6 ранее правильных конкретных free-answer instances потеряны в каждом replay arm, ни одного нового exact. Не выдавать сохранённый EOS или правильный промежуточный apical score за сохранённый ответ.

## G6: прежнее знание — множество source instances, не итоговая сумма

Результат не меняет прежний P7 отчёт; это **новая точная независимая set-intersection диагностика**, ранее aggregate9/16 не разделял старые и новые ответы. Pristine→reverified acquired действительно даёт5 strict hidden components, 13/16 direct exact instances. После relation supervision:

| Arm | Aggregate direct exact | Старые из исходных13 | Потеря прежних | Новый exact из прежних неправильных | Strict old component refs |
|---|---:|---:|---:|---:|---:|
| Stock |9/16|9/13|4|0|2/5|
| Geometry |9/16|8/13|5|1|3/5|
| Sham |9/16|9/13|4|0|2/5|

Реальные source-level old losses geometry: R03 обе held формы2/3, R09 формы2/3, R10 форма2. Новый exact R11 форма3, key badge-direct-named-962d502b0937f30d60dd4134, замещает один старый ответ. Stock/sham теряют R03 форма3, R09 обе формы, R02 форма3. Geometry при этом сохраняет обе формы R02, строго retain R00/R01/R02 (против R00/R01 у stock/sham), впервые квалифицирует R11 обе формы. Таким образом улучшение числа строгих компонентов **не равно сохранению старого набора ответов**, а равная aggregate9/16 скрывает дополнительную потерю прежнего instance. scorecard.json хранит абсолютно точные old-correct, retained, lost, newly-exact keys и strict component witnesses; receipt_index.json связывает каждый с ref и независимой формой. В zero relation прямой panel после каждого arm не повторялся, owner rollback exact, но gate old-instance retention оставлен MISSING, не подставлена копия acquired panel.

Применение: promotion требует оба — сохранение ранее освоенных конкретных ответов и сохранение strict direct components, а также реальный gain над stock **и** sham на held, role, query, actual first/continuation/EOS и физически доступные решения, отсутствие source/teacher conflicts и exact admitted evidence. Односложная badge+EOS не является тестом длинного continuation. Ни один из рассматриваемых real runs не получает RESEARCH_GATE_PASS или release. Синтетический all-pass проходит только research gate, release остаётся false.

## Воспроизведение

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    python3 run_scorecard.py --g10-raw G10B_3567.jsonl --ask-raw raw-3739.jsonl --ask-audit audit-3739.json --out scorecard.json --index-out receipt_index.json
    python3 -m unittest -v test_qualification.py
    sha256sum -c SHA256SUMS

G10 raw и Ask raw доступны из lossless archive parts в соответствующих исследованиях (decompress as documented there); freeze check verifies underlying raw SHA before result output. P6/P7 compact audit directly in Blue plus archive pins. Ask audit external branch ask-to-test/wave5-independent-8207219056/typed/audit-3739.json. No owner, CPU only, no GPU inference. Synthetic tests include wrong target joins, hidden component without two independent forms, first-correct EOS-only correction, unknown targets, equal aggregate/new answer substitution, eventless, missing evidence, source conflict, dose mismatch, stock/sham equality, owner/hardware incomparability and all-pass synthetic no release. Raw-free normalized inspection: python3 run_scorecard.py --normalized receipt_index.json --out inspection.json (verified_adapter intentionally false, cannot qualify).
