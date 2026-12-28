# V617 — Actual paired pre/post source feature drift and leave-prompt-out transport
Two independent actual input-role learning owners (6091/6093). Verify both A_pre and A_post archives against actual physical receipt and W anchors; match each teacher position by prompt key, position and target identity **only for indexing an already recorded pair**. No target enters the transport fit. 26/26 matched eventful rows per owner, no gained/lost eventful positions, no exactly equal feature rows; dimension 516.

Minimum perturbation ridge transport (T=I+B^T(BB^T+0.1I)^{-1}(A-B)), where A represents pre-B actual feature rows, B post-B rows. Leave one entire training prompt out for each fold; fit solely on other matched sensory feature pairs, apply to the left-out post-B features. This is read-only geometric evaluation on teacher data, not a heldout free-generation evaluation.

| Seed | Baseline mean L2 | Leave-prompt-out transformed mean L2 | Baseline cosine | Transformed cosine |
|---|---:|---:|---:|---:|
|6091|0.641798|0.314534|0.947591|0.986152|
|6093|0.453786|0.281902|0.973736|0.990050|

Observed feature drift is structured enough for a low-rank map to reduce paired error across omitted training prompts. A_pre capture was before acquired W fit, and A_post after actual B training, so this is not isolated physiological drift or a physical counterfactual. No W modified in this diagnostic, no claim of causal retention or actual generated answer improvement. V615 native old-W restoration control separately isolates a real mechanism. 310 selected tests on detached main including leave-prompt-out transport and earlier constraints; research only.

Additional V616 same-seed hippocampus-only B condition: 26 actual paired eventful rows, mean L2 .539610→.272638, mean cosine .963185→.989878 when using the same fixed leave-prompt-out ridge rule. A is retained in actual pre/post free behavior and acquired W unchanged; physical representations nevertheless drift. This further separates measured drift from inevitable catastrophic forgetting. As with the two original panels, pre features were captured before acquired W, so attribution remains descriptive, not isolated physical intervention.
