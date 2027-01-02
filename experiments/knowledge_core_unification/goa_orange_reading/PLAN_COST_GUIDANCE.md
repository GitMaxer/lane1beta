# R19 detached cost advice: no automatic plan selector

R19 does **not** implement a new source reader, similarity metric, geometry,
decoder or source authority. It measures and predicts the workload cost of
existing exact R01/R10/R11/R13/R14/R15/R18 read options. Every measured rank
still goes through the original exact source scorer and live same-owner
qualification. A cost recommendation has no capability to issue a ZAP
activation, a prepared view, a role address or a fact.

The frozen development model, independent CAL gate and HELD workload
measurement files are research artifacts, not runtime dispatch tables.
**CAL gate failed**: conservative model improved little over the explicit
R16-like simple policy and did not clear the predeclared 2% material gain.
Retain existing explicit simple guidance in READING_SELECTION.md; the
fitted model may be used for advisory predictions/abstention only.

## What a declared workload must specify

- Actual source page count and native composed payload width (C entrance
  remains 64D, native pair payload can be wider).
- The anticipated number of reads sharing one current prepared view.
- Current authorized source scope and number of continuous populated zone
  runs; selected page fraction, not a guessed ZAP activation.
- Actual caller threshold, not an inferred top-k cutoff.
- Incremental working-memory ceiling, including retained prepared arrays and
  temporary setup/score/qualification scratch. Existing HKB source payload
  is not counted again in this incremental reader proxy.

An optional source-only covariance/coordinate energy probe can provide
profile features, but it reads actual authorized source pair payload and
costs CPU, source bytes, memory scratch and one census. Its cost is charged
even if advice later retains the simple plan. No profile for one-off/high
threshold workloads. Do not silently use HELD labels, query outcomes or
unqualified source geometry as an authority feature.

## Advisory example

~~~python
from .plan_cost_selector import Workload, gated_advice

# model: frozen development model["model"], NOT a native owner.
w = Workload(pages=observed_pages,
             width=native_payload_width,
             selected_fraction=declared_current_scope_fraction,
             runs=declared_contiguous_zone_runs,
             threshold=actual_caller_threshold,
             reads=anticipated_reads,
             memory_cap=explicit_incremental_budget)
advice = gated_advice(model, w, frozen_cal_gate["gate"])
# Failed CAL: advice["recommended_plan"] is None, no profile requested.
# explicit_simple and hypothetical predictions are diagnostics only.
~~~

The returned predicted intervals and memory envelope are measured-model
estimates from a particular CPU host, not a hard runtime memory guarantee
or universal latency estimate. RAM cap misses/exclusions are evaluated
against actual observed tracemalloc setup/query peaks on the benchmark,
which are themselves sample-based allocation proxies, not total RSS or
worst-case proofs. Re-measure setup/query/qualification on the target
environment before a real change. An invalid or unsupported source view
must refuse preparation/read; never replace it with approximate rank.

## Explicit baseline guidance remains

- One/few reads or tight budget: direct R01.
- Repeated high threshold: canonical R10 can be strongest; full pair
  preparation may never amortize.
- Repeated contiguous ordinary scope and sufficient memory: R11 full slab.
- Medium retained budget: exact source-energy residual R13, use R14 only
  fragmented scope; R15 only explicit very selective threshold if residual
  already resident.
- Learned R18 pair projection only as a measured optional correlated-source
  candidate at lower cap; no general preference over R13.
- Source/current activation changes invalidate prepared views. Revalidate
  the actual owner and source before any read, and charge rebuild/profile
  if needed. A stale prediction/profile cannot preserve source authority.
- All consumer receipts must pass exact live qualification as before. A
  combined multi-role score is not a role-specific RACR address.

R19 compares actual setup + anticipated N times measured query and live
qualification mean, plus profile and selector CPU. Workload grid rows
reuse fixed query measurements under different N/caps; they are not new
independent observations or actual repeated execution of N queries.
Oracle regret is relative to the cheapest *measured-feasible* arm under
the observed allocation proxy, not a possible future universal optimum.
