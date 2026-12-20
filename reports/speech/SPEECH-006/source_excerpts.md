# Compact source excerpts / static trace map

- `flat.py:3485-3502`: `_train_wave` sets `life.training_active=True` and restores the previous value in `finally`.
- `flat.py:3713-3724`: `life.training_reward(...)` is called before `_prepare_language_query`.
- `integrated.py:1714-1719`: reward path updates `reward_baseline`, calls chemistry reward, increments reward event count.
- `integrated.py:833-834`: plasticity gate depends on organism/core learning flags, `training_active`, and positive modulation.
- `integrated.py:340+`: `plastic_override` temporarily changes `training_active`; it is not independent unless the outer state is held fixed.
- `flat.py:2699-2707`: dwell signal is derived from normalized entropy of basal logits.
- `flat.py:2796-2842`: output mapping differs by auxiliary-head mode; the exact extractor contract is in `diagnostic_contract.py`.
- `flat.py:1604+`: `evaluation_context` disables learning across objects and freezes selected intrinsic/homeostatic learned parameters; it is not simply a weight read-only switch.
- `integrated.py` whole-organism tick advances chemistry and multiple organism subsystems; NREM may run queued replay when replay/learning gates are open. This is why a zero-vector tick must be reported as `ZERO_INPUT_LIVING_TICK`, not passive rest.

Line references were verified against the unchanged source hashes recorded in `source_manifest_after.json`. The behavior listed above is static; dynamic causal effects were not measured in S006.
