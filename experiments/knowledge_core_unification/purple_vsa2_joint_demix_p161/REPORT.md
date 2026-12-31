# P161 — Joint full-vocabulary numerical demixing: qualified capacity prototype

Two independent actual BPE source fixtures, growth 144→240→384, global competitor vocabulary retained, immutable M. Successive strongest numeric component cancellation; independent source support veto only, no label supplied to numerical winner/no memorized outputs. Compare strict and normal predeclared thresholds.

| Seed | Keys | Threshold | Direct256 | Direct512 | Demix256 | Previous retained | Numerical residual | Demix ms |
|---|---:|---|---:|---:|---:|---|---:|---:|
|10693|144|strict|138|144|134|0/0|722|53.70|
|10693|144|normal|138|144|144|0/0|0|75.93|
|10693|240|strict|224|240|218|129/134|1698|141.76|
|10693|240|normal|224|240|240|144/144|0|190.94|
|10693|384|strict|353|384|350|207/218|2412|395.65|
|10693|384|normal|353|384|384|240/240|0|451.42|
|10699|144|strict|140|144|138|0/0|420|55.12|
|10699|144|normal|140|144|144|0/0|0|58.09|
|10699|240|strict|231|240|226|138/138|936|135.77|
|10699|240|normal|231|240|240|144/144|0|151.65|
|10699|384|strict|360|384|357|213/226|1848|416.22|
|10699|384|normal|360|384|384|240/240|0|483.34|

Normal threshold passes **both** seeds, 768/768 distinct final sense keys, direct256 713/768, direct512 768/768. All old accepted keys retained, 192 independent negative source queries refused in normal mode, zero false acceptance/wrong answers, exact zero residual after cancellation on every level. Final signal+packed code bytes unchanged 65,632 vs 131,264 at D512 (50% reduction). This does not claim learned semantics or a physical neural readout. Strict threshold NO-GO; full demix costs extra computation (up to 1,728 key-scoring rounds at final 384, ~0.45–0.48s here). Next step on-demand fallback only for pages with refused requested key. No default.
