# Lane 1 — private SynOut readback and externally-clocked quiet comparator
**28.12.2026 · P0 detached runtime research · no activation or merge**

Continuation of [Optimization Deep Research](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md). Two independent, source-pinned comparators on **actual native training**, not synthetic kernels. The production runtime and the public API are unchanged.

**Main result:** the readbacks are truly exercised and removable in the scoped experiment: warmed native CPU profiles show **68→28 scalar-read operators** in the discard-SynOut arm (−40), and **68→40** in the quiet-only arm (−28), across 20 real column learning calls. Native owner, physical frames, score/credit receipts, version deltas and free output match exactly. However, the apparent first telemetry-on CPU time gain did not replicate. No stable wall speedup or GPU result is claimed, and no default is activated. Quiet-only is the simpler prospective production candidate because it does not change any public return values.

## Audited seam and branch semantics

Runtime pin [66bd740](https://github.com/GitMaxer/lane1beta/tree/66bd740a94804974921c4d4e96e6f6cfeeb805ce); native source digest `6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99`. Active source audit (no archived SpikingConnectome):

- [column.py:48–54](https://github.com/GitMaxer/lane1beta/blob/66bd740a94804974921c4d4e96e6f6cfeeb805ce/ziwago/cortex/column.py#L48-L54) explicitly calls `syn.learn(...)` and ignores SynOut. The step loop at 1263 calls FF/FB/REC; apical credit at 1651/1654/1658 calls FF/REC and optional FB. Same device-transfer order, no new clock owner.
- [synapse.py:1553–2028](https://github.com/GitMaxer/lane1beta/blob/66bd740a94804974921c4d4e96e6f6cfeeb805ce/ziwago/core/synapse.py#L1553-L2028): four terminal SynOut return sites (1684 disabled, 1765 closed, 1798 legacy quiet, 2027 active); w_slow abs/mean host read in each, dw abs/mean host read only active. Constructor SynOut is data-only; these means are return telemetry, not a validation guard. Public callers must still get genuine means and ltp_mask. The disabled branch still validates consumed pre/NO, closed and legacy quiet preserve clock and trace aging; no dropping any event guard, last_ca_gain/last_shunt_gain, update counters, SI, mask, eligibility, or physical write.
- Other explicit active GenesisSynapse call in `hierarchy.py:464` (`col.w_fb.learn`) is OUTSIDE this comparator even if its return is unused. Other .learn sites in motor, dendrite, Mesh and SLL are different receivers. Public direct result uses in tests stay unchanged. Instance observers in `test_v22_column_logic_regressions`, `test_v20_local_chemistry_i09_regressions`, `test_v2_synaptic_transmission_audit` and `test_v20_cortical_clock` are actual contract—not permission to bypass `learn`.
- Quiet-only: stock 1782 first reads `float(quiet_pre.abs().max())`, and sometimes error max, before checking `not external` at 1783. For an externally-clocked synapse both outcomes fall through to the same actual delayed signed DA / local learning path. The detached quiet comparator adds only leading `not external and (...original predicate...)`, retains nested legacy guard and existing pre/nonfinite validation. Public SynOut values remain intact. Explicit signed positive/negative/zero DA in external silence tested, as are legacy quiet and AMP re-entry.

### Implemented detached experiment

`tools/probes/private_synout_readback.py` verifies exact public source SHA256 (`ece10e8d9660f1976262ff596758871ef822df7fa10bd5c26455f95dfe70379a`) and column wrapper SHA256 (`84bb7cf5ed6282b5bd77ba6985a0784de3baf5d1633fa114c0b3ca8d70a066fa`). Source-pinned AST clone changes **either** those four terminal SynOut returns to None (discard) **or** the single exact quiet predicate (quiet-only). Both explicitly preserve recursive AMP-disabled re-entry into their own private closure, original module globals and all other source statements. No combined arm. The public GenesisSynapse.learn method is never replaced. Scope binds only column._column_learn in a disposable single-thread research process, restoring on every exit. Exact GenesisSynapse class/method, ordinary Tensor inputs and original SynOut constructor required for candidate dispatch; custom subclass, instance/class monkeypatch, constructor observer or foreign thread falls back to original public wrapper. Existing foreign column observer causes refusal, not replacement. This is a source-specific experiment on fresh supported native owners, **not a deployable integration or validity promise for arbitrary malformed/custom runtime objects**.

`tools/probes/native_synout_readback_probe.py`: actual public `train_wave_with_neuromodulator_reward(..., training_modules=["spiking"])` on a fresh public-BPE owner, same-owner full transactional restore, timing bracket without profiler/trace, separate short profile with actual column ranges, independent native physical-frame and full-vocabulary pre-update raw score witnesses, real token credit receipts and free generation under strict evaluation rollback. Each report comparison excludes only the two documented wall-time fields throughput_tok_per_sec and elapsed_sec; no other training metric is omitted.

## Native results

Linux cloud CPU, one Torch/BLAS thread; Python 3.12.16 / PyTorch 2.16.0+cpu; seed71, 4×256 native geometry, full **50,257 GPT-2 BPE vocabulary**. Public tokenizer file SHA256s verified by the existing probe. Fresh disposable owner, no private checkpoint, user computer or GPU, no paid resources. Telemetry flags observed [False,False,False,False] and [True,True,True,True] at actual columns.

**12 qualified unprofiled timed waves**, each 4 public lexical supervised pairs, 8 eventful credit receipts and 8 actual SLL updates, 16 physical owner ticks (192 total). All wave arms in each bracket match the same initial/full post native state SHA, complete semantic report and exact restoration including RNG. Candidate arms each executed 80 real qualified column wrapper calls, zero fallback; the actual CPU timing includes wrapper dispatch overhead. These are local causal training updates, not general language learning or retention.

**6 final corrected detailed proof waves**, each one real supervised pair: 2/2 full-vocab raw eventful reads and SLL updates, **all 4/4 actual Integrated.tick frame receipts** (two decoder-present frames plus two earlier physical ticks), same-owner exact rollback. Each telemetry cohort's discard and quiet outputs match stock in full post-state SHA, semantic report SHA, tensor version-delta/added/removed inventory SHA, all actual tick and present-frame hashes, raw complete 50,257 score and decoder read hashes, token credit receipts, and independent free rollout. Actual free output after training the one fixture is `green` with learned EOS in every proof arm; **same trained prompt only, no heldout skill claim**. Raw output and full receipts retained, no hidden inference mask.

### Real CPU operator counts (not CUDA transfers)

Final per-invocation source trace and Torch CPU profiler in actual `LaneColumnLearn` ranges (separate short profiled native wave, 20 column calls). Trace counts unique executed return sites; profiler counts actual operator events. `aten::item` and `aten::_local_scalar_dense` are two views of scalar materialization; do not sum them.

| Proof cohort | Mode | Column calls | Terminal w/dw mean host reads | External first quiet read skipped | CPU item / scalar-dense | CPU mean | CPU max |
|---|---|---:|---:|---:|---:|---:|---:|
| off final (cold stock) | stock | 20 | 20/20 | 0 | 132/132 | 120 | 28 |
| off final (cold stock) | discard | 20 | 0/0 | 0 | 28/28 | 80 | 28 |
| off final (cold stock) | quiet | 20 | 20/20 | 20 | 40/40 | 120 | 0 |
| on final (warmed) | stock | 20 | 20/20 | 0 | 68/68 | 120 | 28 |
| on final (warmed) | discard | 20 | 0/0 | 0 | 28/28 | 80 | 28 |
| on final (warmed) | quiet | 20 | 20/20 | 20 | 40/40 | 120 | 0 |

Cold first-stock off profile has extra unrelated/cache scalar events (132 total versus 68 on warmed stock); absolute differences from that cold first row are not attributed to either change. Warmed off and on v2 actual profiler ranges (archived previous instrumentation) independently gave the **same 68/28/40** and mean/max pattern as final warmed on; old source-line trace values are rejected as described below. Final corrected on proves exactly 40 discarded terminal means across 20 active calls; quiet-only retains 40 public means, removes all 28 observed max/item events (20 first reads plus 8 conditionally reached second reads, evidenced by exact count delta in this matched profile). Other guards/readbacks are not removed. No actual CUDA DtoH transaction, GPU kernel launch reduction, latency or Turing throughput measured.

### Unprofiled wall time (s)

Order reversed between telemetry settings; same-owner restores between waves, stock bracket before and after. Faster of two stock waves is conservative per-bracket comparison. Timings are very short and host variation substantial; no profile/time-sum derived speed claims.

| Bracket | Stock first / last (s) | Discard (s; Δ vs faster stock) | Quiet-only (s; Δ vs faster stock) | Native parity |
|---|---:|---:|---:|---|
| off-v2 | 0.843 / 0.688 | 0.725; -5.5% | 0.685; +0.4% | 4/4 |
| on-v2 | 0.969 / 0.990 | 0.845; +12.8% | 0.741; +23.5% | 4/4 |
| on-v3 | 0.693 / 0.891 | 0.814; -17.4% | 0.797; -15.1% | 4/4 |

First telemetry-on bracket looked beneficial; repeat telemetry-on bracket did **not** replicate. Off quiet essentially ties faster stock (0.685 vs 0.688 s); first on quiet +23.5% time reduction becomes −15.1% (slower) on repeat; discard likewise +12.8% becomes −17.4%. No robust CPU speed admission. These are one seed and bounded 4×256 waves. Next if worthwhile: production review of quiet-only guard as separate one-line semantic patch, then same-host 16×1024/T4/GTX1660Ti baseline/candidate A/B unprofiled wall plus separately annotated short CUDA traces. Do not equate host scalar operator counts with device synchronization time. [Nsight Systems timing guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) and [analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html), [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html): measure actual DtoH, stream waits and kernel/queue/API scopes, no shape-tracing tensor retention in timed comparison, no explicit sync inside per-column timing, no summing unrelated API sync times. Revalidate exact physical frames, AMP, public observers, guards and same-device parity on any production candidate; do not blindly enable this dynamic clone.

## Test and evidence integrity

- 47 new focused unit tests: disabled/closed/legacy quiet/active branches, telemetry off/on, signed external delayed DA in silence, exact tensor bytes, version events, materialized field inventory, AMP recursion and executed source counts, input guard failures, actual direct public SynOut values, subclass/method/constructor observers and exception-safe restoration.
- **233/233 total CPU tests passed** (47 new + 186 existing synapse/physical clock/chemistry/observer regressions; full repo CI not run locally).
- Negative instrumentation evidence retained: first off preflight timed bracket achieved state/report parity, but stock detailed proof refused because `_hetero_ltd_last` and other legitimate scalar-to-tensor fields materialize upon teaching. Repaired version witness records added/removed as well as replaced/in-place tensor versions. First unit suite similarly rejected 14 active cases due this false constant-inventory assumption (33 passed; raw state equality assertions passed before version checks); corrected 47/47. V2 native proof completed all parity but Python repeated multiline return line events; source-line counts there **must not be used** (active 40 counted despite 20 actual ranges). V3 corrected one-per-invocation site counting and added direct actual Integrated.tick coverage; final proof complete both flags, final on repeated timing. V2 unprofiled timing and real Torch operator counts are retained with exact old source in the archive; V3 changes instrumentation only, not the native candidate arithmetic. No reclassification of a failed preflight as passed.

[summary.json](summary.json) aggregates original preflight, v2 and v3 receipts by run and preserves actual measured values; [receipts.tar.gz](receipts.tar.gz) holds five exact raw JSONLs and two matching v2 instrumentation source texts (archived test evidence, not imported or executed by current branch). Archive 163,583 B, SHA256 `d8fbab21dbac8f350e6b151c10de3e9b34c0ef81caa9ee79d5cd0011c0421140`. New probe source hashes separately recorded in start rows; historic reference_main from reused source helper is not the actual checkout pin. No private text or checkpoint bytes.

## Reproduce

Use the repository's supported dependencies and existing verified-public GPT-2 vocab/merges assets at `<assets>/data/gpt2/` (same pinned hashes in start records). Linux cloud, sequential bounded process:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240s \
  python tools/probes/native_synout_readback_probe.py \
  --assets /path/to/public-assets --output new-on.jsonl --seed 71 \
  --telemetry --max-seconds 220
# Omit --telemetry for off, optionally --proof-only for short detailed proof.
python -m pytest -q -p no:cacheprovider tests/test_private_synout_readback.py \
  tests/test_wave30_physics_contracts.py tests/test_wave33_perf_synapse.py \
  tests/test_v22_column_logic_regressions.py tests/test_v2_synaptic_transmission_audit.py \
  tests/test_v20_local_chemistry_i09_regressions.py tests/test_v20_cortical_clock.py
```

On user's Windows machine follow AGENTS.md and tools/limited_run.py; this cycle used only the isolated Linux cloud. Native source, protected checkpoint, public API and default runtime unchanged. No production enablement, merge, or GPU claim.
