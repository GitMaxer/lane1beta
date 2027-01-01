# A62 — geometric uncertainty set для шумного ключа (не source identity)

Медианное дерево A58: FIT только реальные known S/V phase keys. Для наблюдаемого noisy key x и **внешне заданного** радиуса L2 error r сторона гиперплоскости d·x−t сертифицируется, лишь если abs(margin)>r||d|| (+ conservative rounding guard). Иначе сохраняются обе стороны, получаем консервативное множество допустимых leaves. Не доказательство точного BPE identity, истинности или разрешения исполнения. Синтетическая additive key perturbation с точно заданной относительной дозой на каждую 64D phase band, clean actual source bank FP32, source-key partition 4 charts с A60 floor. Все 50 257 кандидатов, неизвестное O. 3 новых seed12001–3, 288 actual HELD bank queries per load/noise/width. Source geometry route from observed noisy key, not opaque ID; every true clean leaf included, 6912/6912; actual correct-target retrieval separate.

| width/load/noise | global correct | hard local correct | certified-only: correct/accepted | union margin correct |
|---|---:|---:|---:|---:|
|256/8/.1|278|241|53/62|243|
|256/16/.3|120|94|0/0|83|
|512/8/.1|288|268|53/53|288|
|512/8/.3|288|225|0/0|288|
|512/8/.6|287|197|0/0|287|
|512/16/0|273|275|275/288|275|
|512/16/.1|270|256|58/60|261|
|512/16/.3|258|220|0/0|229|
|512/16/.6|210|166|0/0|179|
|512/32/.1|130|131|30/70|98|
|512/32/.6|71|45|0/0|40|

A62 cert of side is strictly geometric (even certified chart may yield wrong candidate!), no guarantee numerical retrieval. At moderate noise nearly all branches ambiguous; union max cross-cell margin rescues low load512, but over-reading 4 charts costs more and often worse at high load. Full global remains robust against query noise. Better select exact source-key receipt if available; otherwise require explicit confidence/refusal or globally computed candidate with independent source qualification. Do not mask scores or route by missing answer. This is negative evidence against treating uncertain geometric routing as a source authority. No native. Unit true-leaf bound/refusal tests.
