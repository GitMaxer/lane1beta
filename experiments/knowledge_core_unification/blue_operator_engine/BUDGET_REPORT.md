# BLUE — work-cap preflight before operator selection

Existing selector cost is declared work units, not an actual latency cap;
for native C dense compact fields a count proxy can rank plans incorrectly
(see SPEED_REPORT). `WorkBudget` enforces explicit named limits before
executing a prepared DAG: hash terms, products, pair addresses, phase
channels, complex products/additions, read MAC, normalizations, etc.
Quote propagates *upper bounds* on source supports through phase/unitary
operations and signed CountSketch (cannot know cancellation without
computing it). For true multiway event bind fixed order or all possible
three-factor orders, bound cumulative support before multiplying.
Conservative auto quote accounts for either event/dense outcome.
These are bounds for the reported primitive ledger, not machine
instructions, wall-time, peak RAM or joules. Empty/malformed/unsupported
budget refuses. No physical target supplied.

`budgeted_engine.route` checks each candidate's independently computed
ZAP, filters by quote and hard named caps, then sends allowed plan names
to the existing selector (backwards-compatible optional allowed_plans).
Only chosen operator program is executed; valid delayed learning ticket
can be updated after observed outcome, on execution failure abandon it.
No hidden reward. Scalar selection budget remains separate. Reader
quote overhead counted in end-to-end software measurement; native plan
caller has to account for it as well. If a candidate cannot qualify,
do not hide the refusal by changing h.

Fresh detached stress: 4 seeds, 4 source sparsities, 4 hard product
ceilings, 24 queries/condition (1536 distinct source frames). Four plans:
local, event pair, event true 3-way, dense pair. Compare to static
full-support upper bound and offline exact counter oracle evaluated
only after chosen route. No actual budget violations or unsafe
admissions across all 1536.

| Source sparsity | Queries | Plans admitted dynamic / actual oracle / static | End-to-end median µs |
|---:|---:|---:|---:|
|0|384|576 / 672 / 576|214.7|
|.5|384|703 / 769 / 576|221.4|
|.9|384|1123 / 1133 / 576|196.6|
|.98|384|1152 / 1152 / 576|193.7|

No dynamic eligibility advantage for dense C (under actual native
QR/Walsh practically dense; see TENSOR_REPORT), and conservative quote
can refuse plans whose actual hash cancellations would fit. Strong
benefit only on artificially sparse source. Static caps simpler for
dense. This is eligibility, **not** operator quality, semantic gain,
or native physical evidence. Equal installed parameter budget is not
claimed for the four diagnostic programs. Work Budget and all candidate
weights remain independent of h geometry and target labels.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v \
 experiments.knowledge_core_unification.blue_operator_engine.test_work_budget \
 experiments.knowledge_core_unification.blue_operator_engine.test_budgeted_engine
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_budgeted_engine
```
Full receipts: budgeted_engine_evidence.json.xz. 
