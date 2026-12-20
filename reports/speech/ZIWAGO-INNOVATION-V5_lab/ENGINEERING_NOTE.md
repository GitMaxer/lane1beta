# V5 isolated engineering result

## Code produced or changed in the lab

- `deep_v5_analysis.py` adds read-only diagnostics over the four pinned archive captures. It obtains `presented_input` from the raw position-0 record because the shared lightweight parser intentionally omits that field. CV comparison reports unsupported folds separately from genuine argmax mismatches.
- `operator_math_check.py` evaluates the existing V5 `contrast.py` operator over actual saved prep states and writes per-zone audit data to `output/operator_math_check.json`.

## Integration boundary

There is **no patch to production** and no direct integration into `USNeuronPool.step`. The V5 gate rejects promotion, and the archive lacks the per-cell pre-latch comparator input needed to establish an exact first-tick intervention. `contrast.py` remains an experimental operator; the new checker is a laboratory measurement harness, not a runtime adapter.

The production diff is empty. No model parameters, physiology equations, training rules, checkpoint state, vocabulary, logits, or generation path were changed.
