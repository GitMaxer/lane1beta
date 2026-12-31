# M73 — factored contextual keys and lexical role values
Same actual HAPT source, cohorts and formulations M72. Separates lexical 64D values from context keys used by ordered GRU to bind two roles; shared physical diagnostic projection. Optional same-source formulation consistency, not extra independent evidence.
|Arm|new template positive direction/720|new signed MSE|new cosine|seen positive/720|unseen synonym/720|
|---|---:|---:|---:|---:|---:|
|ordered baseline|408|.006028|.1232|720|365|
|factored|458|.005927|.2033|720|368|
|factored + consistency|428|.005862|.1482|720|371|
Factorization modestly helps held syntax, still insufficient semantic robustness. Consistency improves MSE but weaker direction than plain factored, no clear overall win. JSON M73_FACTORED_ROLE_GEOMETRY.json.
