# G15b seed3661 — фактический центрированный контраст нативного SWR, отрицательный результат выражения

## Эксперимент

Свежий CPU native owner4×256 pinned e6b2d20d6ff68846b574e15449f482e994f4e1d4, 2240.071 с, exit0. Полный независимый actual native аудит PASS, отдельный анализ actual score-code geometry/physical transport PASS. 144 настоящих native lessons/1440 физических тактов и12 actual unique source row/episode traces. 144 действительных локальных SWR replay W writes по .01 matched, сумма1.439999992 logged, независимый recomputed1.439999986. Единый replay owner, ноль подмен logits/target selection в геометрии, точное восстановление common acquired owner/W/tick/sidecar. 360 фактических свободных панелей (15×24) /2520 физических eval ticks/360 полновокабулярных массивов50257. Свежие literal sources отделены от G10b/G14, 12 train +12 held paraphrase, FIT/CAL/HELD2 ref-disjoint groups each. Geometry калибровалась исключительно FIT/CAL actual token-code contrast, без teacher correctness/held. Native teacher только известный записанный trace[0] для SWR replay и обычный actual native acquisition.

## Важное фактическое измерение

12/12 native live traces имеют строгий правильный target-onset top1 среди13 actual native SWR active token columns, медианный gap .4676. Все12 actual native `get_vec64` raw/normalized vectors, stable native weights и positive mixture recovered exactly bitwise; actual centered δ qualified12/12. Positive mixture действительно в значительной степени общий фон: медианный `||μ_uniform||=.258256`, `||δ||=.093468`, `||positive_mix||=.271778`, uniform mean vs positive cosine .941004. Centered vs positive actual source tangent cosine .326576 (distinct geometry, not just rescaling). Это нативное измерение actual token-code mean/contrast, отсутствовавшее в G14 архиве. Оно не означает, что downstream уже использует данное знание.

## Полный отрицательный результат

**360/360 immediate EOS; 0/360 первый правильный content token, 0/360 exact complete generation.** Даже базовый no-replay typed owner на этой fresh source/seed0/24 и24 immediate EOS, поэтому old-correct retention критерий здесь пустой: нет приобретённого правильного обычного поведения, которое можно было бы сохранить. Нельзя объявить no-loss защиту знаний. Свежий genuine acquisition недостаточен несмотря на зарегистрированные episode traces и correct intermediate SWR signal. Все15 заранее заданных arms завершены без выбора по held результату:

| Политика | Actual представленная медианная source angle | Positive/centered/deranged/orthogonal control match | Exact/24 каждой arm |
|---|---:|---:|---:|
| small calibrated |.042264 |24/24|0/24|
| small fixed CAL |.044445 |24/24|0/24|
| Wave8 entropy small |.026459 |24/24|0/24|
| no replay; native stock replay; exact replay fallback |baseline/control |source-specific owner |0/24 each|

Все24 fallback actual physical/read/full score arrays/free decisions byte-identical no replay. Следовательно, SWR W update сам по себе не обязан портить native behavior; включение score-context mixture изменяет контекст. Native unit positive context на свежей базе ухудшил median target−EOS margin ещё примерно −.640 относительно исходного −1.053. Own centered небольшая source residual действительно дошла до actual physical fused context/read/full scores (median first score relative L2 .86% calibrated/.87% fixed/.64% entropy), но median target−EOS margin сдвинулся лишь +.00389, +.00616, −.00164 относительно fallback, не дал ни одного correct token. Матched shams тоже не дали выигрыш. Никакая политика не прошла заранее зафиксированный gate held superiority/no loss/held gain, все 3 отвергнуты для independent repeat efficacy. Centered geometry — real distinctive signal, but not a native language solution in this fresh no-acquisition owner.

Не тратить дальнейший substantial compute лишь на выбор ещё меньшего угла при отсутствии приобретённого native базового ответа. Следующая релевантная связь — правильное настоящее событие/роль/физическая история до SLL и actual endogenous native learning на этих состояниях; если отдельный centered repeat вообще потребуется, prereg baseline-acquisition gate solely train sources до expensive matched arms, не подбирать seed по held. В текущем G15b этого адаптивного отсечения не было; все15 arms выполнены как заявлено.

## Воспроизводимость

`G15B_COMPONENT_MANIFEST.sha256`, `G15B_NATIVE_MANIFEST.sha256`, native actual `G15B_3661_AUDIT.json`, отдельно `analyze_g15b_actual_geometry.py`/`G15B_3661_GEOMETRY.json`, raw3112 строк `results/G15B_3661_RAW.index.json`, 11 gzip parts. Concatenate parts in ascending order then gzip -dc gives exact raw SHA256 `5c34e6480cb603d5140711fab1a93234568df71b6059d2c2d6009b14c6c01cbb`. Original native raw retained. Main/default unchanged, no native efficacy or production permission.
