# BLUE — unified operator control plane and stable numerical lease

User goal: compatible learnable operator library, not another fixed decoder.
`AdaptiveOperatorRuntime` connects generation-pinned PreparedSession, immutable
KnowledgeFrame, independent g per plan, explicit WorkBudget, OperatorSelector,
and delayed feedback. One in-flight query per runtime. A sequence mode
chooses once and holds plan while affordability and exact owner/model/source
pins remain valid; if actual hard cap changes, it refuses rather than
silently changing plan. Volatile mode can choose each read; authentic
previous receipt must be observed or abandoned before the next exploratory
read; when plan changes old cache closes. Inference has no feedback ticket.
No correct token/target accepted at choose. No cached native outputs,
physical clock or HKB facts. HKB authority separately uses BoundOperatorReader.
Default no production enable.

`StableLease` separates onset admission from repeated read: conservative
all-pages WorkBudget quote, then actual independent g each physical/logical
read. Optional full-support registration quote once per exact
model generation (all 64 coordinates nonzero and all pages selected),
valid upper bound for any subset of selected pages. It may over-refuse
sparse requests and never promises latency/energy. Model revise invalidates
generation pin. Selected session caches pure unweighted resonance only;
owner/query/h and monotonic access guard maintained. Costs/caps checked
against actual ledger; no target or delayed feedback after unobserved action.
8/8 unit contracts including stale generation, budget change, no invented
reward, actual cache parity and full-support bound.

## Exact recorded native logical access replay — detached

Reuses agent query_session receipts with separately reconstructed source FIT
and identical PreparedGeneration digest, actual logged g and h; 144 eligible
bridge accesses owner12149, 191 owner12157, **335/335 exact output hashes**
for all methods. No new physical ticks. Fixed recorded plan chosen for
parity test, not comparison of selector quality. 
Invocation time includes setup/close and on-read arithmetic. Per-sequence
median aggregated per access; different timing repetitions are not
independent scientific seeds. Shared static registration cost separately
measured ~110–274µs once per stage/model set.
Final comparison:

| Method | owner12149 µs/access | owner12157 |
|---|---:|---:|
| strong PreparedResonator/read every access |140.49|151.13|
| direct PreparedSession |106.96|87.25|
| full runtime facade with source quote reuse |269.99|165.30|
| one-shot source-specific lease |259.09|152.64|
| pre-registered full-support lease |155.80|117.32|

Direct minimal PreparedSession remains simplest hot path and consistently
fastest. General runtime checks have significant cost on short native
query sequences. Static lease can improve reader time on some workloads
but not both here. Use the high-level facade for clear control-plane
contracts/testing, not a claimed native latency win. Source-specific hard
caps and full-support conservative caps are distinct; generation registration
amortization matters. No physical performance/energy claim or automatic
promotion. Existing native cache test after deterministic trained rebuild
refused full-state pin, so native score parity **not yet qualified**;
these are exact detached replays.

Existing earlier measurements before quote/lease refinements retained as
operator_runtime_evidence.json.xz and operator_runtime_lease_evidence.json.xz;
final operator_runtime_static_lease_evidence.json.xz.
Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v \
 experiments.knowledge_core_unification.blue_operator_engine.test_operator_runtime \
 experiments.knowledge_core_unification.blue_operator_engine.test_stable_lease
PYTHONPATH=<HMT14-overlay>:<checkout>:<torch-deps> OPENBLAS_NUM_THREADS=1 \
 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_operator_runtime \
 --assets <exact-native-assets> --evidence query_session_evidence.json.xz \
 --out operator_runtime_static_lease_evidence.json.xz
```
