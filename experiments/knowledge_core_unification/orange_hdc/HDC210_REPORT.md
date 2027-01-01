# HDC210 — isometric signed HDC transition geometry

Actual native basis Gram eigen range .4855–4.3008 (condition8.86). Tight frame Q=(EE^T)^−1/2 E gives FP64 max QQ^T−I 3.33e−15, FP32 5.96e−7. Four orthogonal signed permuted blocks exactly preserve mathematical Euclidean cosine with 256 total dimensions and no matrix multiply; independent signed code block mapping, not additional information beyond 64D afferent.

| Encoding | Max actual synthetic cosine error vs original u·v | Same-source actual cross-time mean (12 pairs) | Actual cross-identity mean (72 pairs) | Isolated median µs |
|---|---:|---:|---:|---:|
|Native signed random projection|.20867|.99308|.00668|18.62|
|Whitened tight frame|4.2e−7|.99254|−.01686|19.38|
|Four signed orthogonal blocks|2.4e−7|.99254|.03303|16.52|

Final timing precomputes FP32 Q, no per-call conversion. Actual source MAP signs retained. Tight frame improves geometry accuracy, not all source-mask cross-interference; raw signed already excellent for this panel. Four-block isolated operation ~1.13× vs native signed, not whole native performance, actual source/basis fixed. Do not select or change trained W based on geometry alone; HDC205 native signed learning first, new tight-frame model needs own matched native training tests.
