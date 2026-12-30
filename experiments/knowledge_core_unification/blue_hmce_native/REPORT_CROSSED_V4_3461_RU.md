# V4: независимые факторные контрасты в настоящем 516D native read

**Итог:** реальная физическая геометрия входа переносит некоторые наблюдаемые
семантические факторы до native SLL read. На одном свежем read-only CPU
owner, source-disjoint FIT/CAL/HELD: stock подтверждает 2/8 устойчивых
факторных направлений, matched source rotation3/8, adaptive5/8. Это не
обучение ответам/декодеру и не квалификация реального writer. Часть эффекта
адаптивной геометрии воспроизводится согласованным геометрическим sham;
не доказано общее преимущество typed ориентации. Есть реальные
недостатки stock input filter для числового значения и буквального opaque
ref; отдельный G8 исследует этот механизм причинно.

## Проспективный source design

Seed3461, frozen V4 source design SHA32a924a4…, V1 atlas ca2a99…, exact
native runtime87de8c34…, Flat4×256 native coincidence SLL, GPT-2 BPE50 257,
Torch2.14.1+cpu/numpy2.3.5. Compact source certificate 120 реальных источников
из заранее заданной V4 foldover звезды: 20/группу, 6 непересекающихся
ref pair групп, 40 FIT /40 CAL /40 HELD, по2 групп на split. Все7 двоичных
factor marginals сбалансированы. Для каждого split 4 непересекающихся
exactly-one-factor pairs/2 ref groups (orientation/template/context/query/
quantitative/categorical/alias) и20 identity-set pairs. Никаких composition
novelty rows, никаких новых реляционных знаний; поздняя корректировка
V7 novelty не меняет этот frozen V4. Факторы из exact raw-byte spans обеих
сторон источника, не метки ответа. Atlas только FIT/CAL, после этого frozen.
Никакой teacher inventory в native read, никакой W update. Режимы stock,
source-aware .35 rad adaptive, matched orthogonal source rotation sham.
Эксперимент одного исходного owner, каждое чтение и arm exact rollback.

Выполнены 360 actual source reads (все360 first-eventful), +4 stock wrapper
parity, 1456 physical free ticks, 728 complete 50 257-score receipts,
360 actual source geometry joins, 3/3 exact pristine restore. Native read
516D реально наблюдался, а не сгенерированный detached суррогат. CPU 1589.3s,
peak RSS995576KiB. Никаких train ticks/teacher/updating. Нет GPU/energy claim.

## Факторная основа V3 (отдельная detached проверка)

Матрица нормализованных фактических разностей read двух источников,
различающихся ровно одним исходным фактором. FIT basis удаляет nuisance span
других факторов, CAL проверяет projection capture против equal-rank
nuisance-null random basis sham и unrelated-factor capture. HELD берёт
новые независимые source groups, не fit и не requalify, exploratory same
thresholds. Geometry-level rotated sham и basis-level equal-rank sham —
разные controls; не смешивать. FIT/CAL basis SHA при held audit совпал
с основным exact native read audit. Ни один proposed writer update не
применялся.

| Factor | Stock CAL / HELD | Adaptive CAL / HELD | Geometry sham CAL / HELD | Прошёл CAL+HELD stock / adaptive / sham |
|---|---:|---:|---:|---|
| categorical |.422/.381|.583/.486|.277/.359|yes / yes / yes|
| context |.555/.562|.329/.339|.497/.526|yes / yes / yes|
| quantitative |0/0|.266/.274|.291/.302|no / yes / yes|
| query |.0318/.0146|.315/.318|.244/.104|no / yes / no|
| template |.0078/.0105|.265/.295|.158/.139|no / yes / no|
| orientation |.0679/.0748|.0744/.1471|.1057/.1035|no / no / no|
| identity_set |0/0|.0592/.1240|.1889/.1328|no / no / no|
| alias |.0120/.0177|.0555/.0461|.0298/.0349|no / no / no|

Для всех qualified факторов independent HELD equal-rank basis sham capture
.0011–.0135, unrelated-factor .00599–.0427. Все CAL/HELD pair support
обеспечены реальными eventful read. Поддержка query/template в adaptive —
новая структурная чувствительность actual native read; различение шаблонов
не обязательно желаемо (перефразирование должно сохранять отношение).
Context capture ухудшается в adaptive относительно stock/sham; numeric
восстановление имеет и geometry sham, даже чуть сильнее adaptive. Нельзя
суммировать число qualified факторов как общий показатель качества.

## Физические коллизии и смысл

Stock identity-set: во всех трёх split **20/20 exact read + full-score
collision pairs** (60 всего); quantitative **4/4** в каждом split (12 всего).
В raw V4 наблюдаемых source bytes ref и числовое свойство фактически есть;
штатная фильтрация/representational path может отбросить их. Adaptive и
rotated source transport снимают exact read/score collision во всех
этих парах, но независимая identity-set basis все ещё unqualified.
Held orientation median read cosine stock .998685, adaptive .968085,
sham .951943: физическая различимость выросла у обеих геометрий, но
CAL/HELD stable orientation basis отсутствует. Numeric held cosine 1.0
stock, .999422 adaptive и .999440 sham: отличие мало, но стабильное в
соответствующем фактическом факторном направлении. Это согласуется с
необходимостью исходного source witness. Не утверждается, что организм
самостоятельно узнал идентичность или числовое/ролевое знание.

## Reproducibility

`CROSSED_V4_PREREGISTRATION.md`, `crossed_v4_adapter.py`/`run_crossed_v4_read.py`
4/4 component tests, exact launch SHA manifest, `audit_crossed_v4_read.py`
(native physical and V3 basis), `audit_v4_held_contrast.py` independent held
matched contrasts, `results/crossed_v4_read_3461.*` complete raw archive.
Raw 233465582 bytes,377 JSONL lines SHA256
`3f6604347d9f77f6a34cf70446ef10be9fcdb17e605af4141fc8deecaee16c04`, five
lossless gzip parts; independent packed held audit byte-identical to raw.
All exact runtime/source/atlas evidence, no production activation or main.
Next: native true source-only quantitative/ref preservation, trajectory
invariance and causal credit writer only against CAL-supported factor/held
witness with matched geometry and equal actual writer dose. No write authority
from this read-only or detached basis audit alone.
