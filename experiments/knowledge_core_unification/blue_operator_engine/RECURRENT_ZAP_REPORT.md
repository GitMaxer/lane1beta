# BLUE — causal prior-state ZAP gate (not default)

`PhysicalObservation` binds one owner's prior actual physical clock and
local ATP/ADO, load, spike ratio, delivery. Immutable arrays. `RecurrentZAP`
has independent page→physical-zone mapping, optional resource feedback
and explicit selection cost caps. Uses only **earlier** observed physical
state; rejects same/future ticks, foreign owners, nonmonotone state,
unaffordable page sets. h not altered. Selects top feasible pages and
normalizes independent g; baseline and shuffled zone sham same declared
cost cap. Inference doesn't mutate feedback. Locality mapping must be
qualified independently: mapping is not inferred just because two
physical zones and eight HKB pages exist. Current resource-pressure
formula is a heuristic; default `qualified=False` falls back to original
base logits. No actual energy or semantic claim.

## Actual prior-tick prediction, strong time-only control

Reuses real chart native receipts 13217/13219 (5,424 physical ticks
already counted; **0 new ticks**), 48 FIT, 32 CAL, 32 HELD source tuples
each, six actual operator conditions; predict next tick from previous
actual per-zone chemistry/activity/mesh, or router input. Fit ridge and
select lambda only CAL. Shuffled local state within each split/arm/time/
zone keeps phase/time distribution but destroys source linkage. Learned
regression does not see target tokens or next tick before prediction.

Each owner 1,152 HELD zone-time observations, 384 eventful. Strong
time+zone fixed model already predicts availability **1152/1152 both**
because actual eventful tick always same. Local state without clock
also gets all event decisions but no superiority. Details:

| Held source | time-only eventful spike ratio MSE | time+local | time+sham-local | time+router |
|---|---:|---:|---:|---:|
|13217|.0000744|.0000737|.0000737|.0000361|
|13219|.0001487|.0000347|.0000347|.0001619|

Local state appears to improve amplitude error on seed13219, **but
sham-local is exactly equal**; no local source-specific qualification.
Router history effect is opposite across two owners. Similarly for actual
local Mesh energy MSE: time-only .02086/.04054; time+local .02100/.02373;
time+sham-local identical .02100/.02373. Thus no reason to activate
resource-dependent ZAP based on this panel. Short fixed-window
physiology is dominated by known timing and saturation. A prospective
longer or variable-availability physiological panel with source-disjoint
controls is needed before learning a local state→ZAP policy.
This is forecast diagnostic, not native training nor causal intervention.

Reproduce with chart typed receipts reconstructed (NATIVE_CHART_REPORT):
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_recurrent_zap
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_recurrent_zap \
 native_chart_evidence_13217_packed.json.xz native_chart_evidence_13219_packed.json.xz \
 --out recurrent_zap_evidence.json
```
