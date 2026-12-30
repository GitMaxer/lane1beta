# HDC207 — matched represented norm detached residual migration

Corrected initial runner variable shadowing before final repeat (first attempted run failed reporting; no result used). All four synchronized actual feature score arms complete. Four source TRAIN steps, one nonzero shared feasible norm .04840249, three zero steps, all accepted with exact positive TRAIN margins; actual FP32 applied norm equal to <1.1e−9 across forms. Actual B1/B3 old first winners6/6 in all arms, held2/2; original B3 baseline3/6.

| Arm | Changed columns | Logical changed bytes | Equal applied norm | B1 min margin | B3 min margin |
|---|---:|---:|---:|---:|---:|
|full native clone|9|18,648|.04840249|.09888|.10000|
|raw residual|9|9,288|.04840249|.05220|.04181|
|absolute residual|9|9,288|.04840249|.05220|.04181|
|signed residual|9|9,288|.04840249|.05248|.04181|

Correction storage ~50.2% smaller at equal represented update norm but reduced minimum margin; all residual forms nearly identical on this source/owner (no special signed advantage). One recorded nonzero detached update, prior known feature reuse, no new physical learning or full generated EOS. Base common W unchanged when using residual, explicit scoped old source only; future native residual implementation must establish actual source proof and genuine local pending credit under combined model. Not a production candidate yet.
