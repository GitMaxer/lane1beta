# Blue03K — full capitalized public-BPE literal pool capacity
Detached extension of Blue03D, no native decoder training. Exact full set of **10,391** uppercase-leading public GPT-2 BPE alphabetic literals of length 3–12, two actual native VSA-BPE seeds. Eight orthogonal relation operators and one 24D role block give **83,128 relation-bound codes per seed**. Exact chunked dot product enumeration, not approximate nearest neighbor; same-literal cross-facet orthogonality checked separately. Intrafacet Gram is preserved by construction (same result repeated for all 8 facets). Used the conservative two-context perturbation risk threshold .955801535978 and native .985 merge threshold.

| Seed | Max distinct-literal cosine within a facet | Max distinct-literal cross-facet cosine | codes with any bare cosine ≥ .985 | codes with possible near alias under .0625-rad bounded context |
|---|---:|---:|---:|---:|
| 3013 | .901268 | .900028 | 0/83128 | 0/83128 |
| 3041 | .876889 | .915097 | 0/83128 | 0/83128 |

4096 subpanel also 0 near or possible pairs. Same-literal across all distinct operators max absolute cosine <1e-6 (explicit checked). Thus the earlier capacity result holds in this larger fixed literal pool without selecting a favorable vocabulary subset. Exact 8-fold relation capacity is algebraic; source authority still needed and the result does not establish that a 24D role compartment or the physical token-Mesh can actually train/retain all those codes. Many capitalized literals are not people; multi-token, multilingual, learned contextual and cross-literal path capacity remain distinct questions. No claim beyond sampled encoder seeds or direct actual native spikes. CPU wall 83.403 s, guard RSS peak345.4 MiB exit 0. Source vector and chunked comparison artifacts included.
