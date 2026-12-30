# HDC18 — remember exact failed candidate proofs within immutable source scope

A rejected candidate pointer cannot authenticate the same exact source commitment later, so don't re-test it after residual changes. Rank only fresh candidate proofs, subtract only verified binding. Fixed cap 8 distinct proofs/key, stable tie order, exact cumulative residual and read-only epoch/directory. 72 panels (4 new seeds ×3 loads ×3 encodings ×2 noise), 4 methods, 288 decodes. No wrong verified; wrong-commitment control never emits pointer. This is source-assisted decoding, not unsupervised retrieval or new factual authority.

At highest M1024 (4096 associations per encoding/noise), old top1 vs fresh1:

| encoding | signal | verified old→fresh1 | total proof checks old→fresh1 | CPU sum old→fresh1 |
|---|---|---:|---:|---:|
|MAP1024|clean|473→1449|28036→26983|2.14→2.47s|
|MAP1024|perturbed|472→1469|29840→26868|2.14→2.40s|
|SBC16×64|clean|464→1377|28073→27339|2.66→3.31s|
|SBC16×64|perturbed|364→1161|25826→28025|2.75→3.62s|
|SBC32×64|clean|1260→2639|26142→22360|3.53→3.41s|
|SBC32×64|perturbed|885→2171|27475→23664|3.72→3.01s|

At M512 clean MAP, 640→1395/2048 and fewer proof checks; noisy SBC32×64 1060→1801/2048. At M256 clean MAP/SBC16 both old/fresh1 fully recover; fixed fresh4 wastes budget prior to cancellation (e.g. 903/1024 MAP vs 1024/1024 fresh1). The tested adaptive rank-width produces same verified cardinality/proof counts as fresh1 across this corpus; no additional benefit established. Fresh1 is the best candidate for further study: clear capacity improvement under severe overload, CPU cost mixed, unresolved remains. Do not equate exact external proof hash with factual authentication or discard exact directory. Next: confidence-prioritized proof scheduling and exact incremental sparse score maintenance to lower repeated scoring cost while preserving capacity.
