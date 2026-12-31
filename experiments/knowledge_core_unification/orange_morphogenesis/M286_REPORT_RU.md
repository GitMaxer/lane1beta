# M286 — negative control: random nonlinear hypervector embedding vs raw state composition

Six fresh actor-separated panels, same actual HKB one-step model receipts, same FIT actor weight, CAL ridge selection. Fixed bipolar 47→128/256/512 projection + tanh, raw+hypervector hybrid and raw linear residual. Recursively predict 1–3 steps from observed first prior only. This tests nonlinear random features, not VSA role binding. Mean actor-balanced held MSE:

| Model | h1 | h2 | h3 |
|---|---:|---:|---:|
| Raw |.042765|.049015|.052167|
| HDC128 |.044054|.049589|.052945|
| HDC256 |.043244|.048891|.052341|
| HDC512 |.043040|.048872|.052282|
| Hybrid128 |.042830|.048882|.052203|
| Hybrid256 |.042795|.048914|.052217|
| Hybrid512 |.042794|.048909|.052190|
| CAL-selected |.042780|.048936|.052140|

CAL selects raw in4/6, hybrid128 and256 each1. No meaningful advantage from higher-dimensional random-feature projection; hybrid tiny aggregate h3 change versus raw <0.1%, not worth extra compute/storage as default. Source-current exact receipt checking, independent groups, no factual inference. Focused test repeat exact, bounded predictions, stale refusal. [KIT](https://doi.org/10.1089/big.2016.0028).
