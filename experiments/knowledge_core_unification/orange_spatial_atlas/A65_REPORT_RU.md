# A65 — source-current floor policy как явная геометрическая версия

Добавлен explicit optional SourceBandAtlas policy floor, прежняя greedy остаётся default; policy входит в pin chart, owner receipt и текущий layout, не скрытая readout поправка. Бюджет 256D/4 charts, 3 seeds12201–3, 216 synthetic lifecycle operations per policy (реальные external HELD SVO tuples после exact train/dev exclusion; insert/delete/key-move/value alternative, не chronology внешнего мира), full-vocab numerical one-shot candidate gate. Exact canonical layout rebuild со всеми source corrections, stale lease blocked. Floor требует ненулевую полосу для каждого занятого chart при достаточном общем бюджете; data allocation remains separate from source authority.

|policy|exact rebuild|layout changes|stale lease refused|unfunded occupied chart count|queries ranked /216|source-qualified|protected scalar coords|
|---|---:|---:|---:|---:|---:|---:|---:|
|greedy|216|160|216|171|156|107|5632|
|floor|216|160|216|0|216|152|6144|

60 pre-rank refusals eliminated, 45 more correct source-qualified candidates; wrong numerical candidate still fails gate. No actual conflict happened among prospectively selected query keys in this series; unknown/conflict tested separately in contract tests. Policy-specific chart digest test and 3 source tests passed. Layout-changing events not represented as a cheap same-key local edit. No native/production change.
