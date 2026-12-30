# G12 — настоящее нативное сохранение distinct pre-cleanup cue

**Итог механического прогона:** подтверждена причинная физическая
исправимость коллизии, локализованной в 3481: реальный source/facet cue
после штатного положительного CA3 retrieval можно сохранить как вход
нового нативного эпизода, не заменяя его уже сохранённым полюсом и не
вмешиваясь в ответ. В этом строго малом опыте все12 квалифицированных
входов реально прошли оригинальную физическую preparation → decoder
memory q → actual native CA3 writer и добавили новые **физически различные**
rows. Главное: различимость сохранилась и на свободном чтении после
обеих фаз. Отдельная роль source-key не доказана: совпадающий
source-deranged sham с таким же сохранением cue даёт тот же структурный
результат. При 4 уроках/фазе приобретённые ответы отсутствуют во всех
arms, поэтому **нет efficacy/retention или production claim**.

## Зафиксированная реализация и реальный owner

`G12_PREREGISTRATION_RU.md`, seed3571 mechanical AB, native CPU Flat4×256,
exact runtime87de8c34…, GPT2 50 257, Torch2.14.1+cpu/numpy2.3.5. Frozen
`G12_SOURCE_PINS.json`, native method45b6c241…, clone db9e5a2e….
72 source-only prompts frozen exact byte/BPE; два independent hidden
facet codebook (color/symbol, все8 target tokens absent source bytes и
source ids), teacher только в обычном supervised native runner. Четыре
урока на каждую из двух фаз каждого arm; evaluation5 на каждый этап
(2 train,1 known paraphrase,1 new partner,1 unseen ref geometry-only),
не полный 96+96. Прямое source/facet route не равно autonomously learned
role parsing; теги и role/facet literal из реального исходного текста.

Фактический targeted trigger: positive primary cleanup, actual q normalized,
max native all-bank cosine<.985, no matching same source/facet qualified
row. Native raw retrieval выполняется и его реальные row/resonance
сохраняются в receipt. Flat новый admitted cue не объявляется retrieved
row/authority; selected resonance0, index не положителен. Оригинальная
физическая preparation unchanged. Никакого target, external generator,
искусственного вектора, override token, synthetic weight writing.

Первый launch остановлен **до owner creation** точным runtime path guard:
PYTHONPATH импортировал идентичный pinned `ziwago` из вспомогательного
worktree, а не выбранной Blue path. Сохранён исходный error log, raw
отсутствовал, zero ticks. Retry только порядок PYTHONPATH (Blue перед
shared helper), те же frozen source/seed/arms, exact runtime и method
hash; не незаметная смена реализации. Реальный stock vs scoped no-admission
clone pristine parity2/2 PASS (exact physical/score/owner/W). Все5
arms нативно завершены, 5/5 exact pristine restore. 40 native lessons,
400 actual train physical ticks,80/80 scored positions,129 free reads
(125 panels+4 parity), все129 first-eventful,716 native free ticks,
158 complete full-vocabulary rank receipts. Actual summed W movement
5.386245 (stock/keyed-only) vs5.386218 (all three preservation arms),
то есть практически равен в этом малом прогоне, не hardware energy
measurement. Peak RSS971604KiB, wall805.91s.

## Actual CA3 admission и физические alias

Independent frozen `audit_g12_native.py`: exact full actual CA3 pole
bank reconstructed via production framed digest before+after every
40/40 observed native writes; all12/12 qualified actual cue transitions
verified source/BPE, actual old positive cleanup row, actual precleanup
vector normalized, max all-bank .961828–.968289 <.985, no fake selected
row, same actual physically prepared q and native writer exact
normalization_max_abs=0.0, new row stored q. Все12 новые rows actual
append. Первая фаза во всех трёх preservation arms 4/4 refused due
no positive cleanup (native empty fallback unchanged, не искусственно
подправленная начальная geometry). Дополнительный независимый
`audit_g12_physical_alias.py` проверил exact physical pole bytes и
различие между количеством rows и физически уникальных vectors.

| Arm | A rows/unique | A+B rows/unique | B new rows | Actual admitted new q |
|---|---:|---:|---:|---:|
| stock |4/4|4/4|0|0|
| keyed_only |4/4|8/5|4|0|
| precleanup_only |4/4|8/8|4|4|
| hybrid |4/4|8/8|4|4|
| hybrid_route_sham |4/4|8/8|4|4|

Keyed-only даёт независимые source addresses, но три физические alias
группы повторно используют A pole bytes. Простое расширение банка
не гарантирует различимость физического onset (согласуется с G7b).
Precleanup-only уже разрешает конкретную source/facet коллизию без
добавления source-key routing; hybrid и route-cardinality-matched
fully deranged sham воспроизводят этот эффект. При механике новые
facet keys не имеют ранее соответствующего route, поэтому наличие
source-key sham не может показать специфическое преимущество роли.

## Свободное настоящее чтение после обеих фаз

Five paired A/B sources: тот же источник/role/template, различается
только literal question facet; 2 trained, known paraphrase, new partner,
unknown refs. В actual retention-A / final-B свободных чтениях сравнивали
exact selected q bytes, native Flat telemetry row, 516D actual first
native decoder read, full50 257 score bytes. Совпадающие пары из5:

| Arm | Same q | Same telemetry row | Same read | Same full scores |
|---|---:|---:|---:|---:|
| stock |5|5|5|5|
| keyed_only |3|5|3|3|
| precleanup_only |0|0|0|0|
| hybrid |0|0|0|0|
| hybrid_route_sham |0|0|0|0|

Реальная физическая выразимость различия, а не только отдельный memory
address: distinct qualified cue survives actual downstream free read.
Но разные scores не означают правильные scores. Все known target exact
ответы после первой и после второй фазы0/4 во всех arms; prior exact
pool пуст, conditional retention undefined (не 0% и не100%). EOS eventful
сам по себе не означает усвоенный ответ. Нельзя считать replay/role/
knowledge learning подтверждёнными. Следующий квалифицирующий опыт:
prospective fresh seed, 96+96 native lessons, all five arm controls,
full32 ordinary exact+EOS known-source gate, held new source and
acquired-specific retention; AB и затем BA/independent seed только
при доступном compute. Не переносить в default/main до проверки.

## Exact reproducibility

`results/g12_3571_initial_import_path_failure.log` (guard, no owner),
`results/g12_3571_mechanical.launch.sha256`,
`results/g12_3571_mechanical.summary.json`,
`results/g12_3571_mechanical.alias.json`,
`results/g12_3571_mechanical/` two lossless gzip parts + index.
Original raw65 190 137 bytes,1204 JSONL rows SHA256
`c6cffc0bcef8e9a0d4fd7bd7ee4f18e482a943a4bb542433973cc043792721f8`.
Both independent packed-index audits byte-identical to original raw
summary. Frozen component sources unchanged; supplemental alias audit
separate. No GPU/T4 or measured hardware energy, no production activation,
no main modifications.
