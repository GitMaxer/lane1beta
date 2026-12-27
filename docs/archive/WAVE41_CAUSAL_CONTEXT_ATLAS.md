# Wave41 — causal context atlas and NeuroTrust hypothesis screen

**Status:** diagnostic implementation with deterministic contract controls; no
master/checkpoint experiment, production change, gain fitting, or G3 result.

## Why

Flat's normalized episodic, readout and TDR context vectors are combined in the
native mesh context construction; CA3 has a separate apical path. Source
reliability is explicitly uncalibrated. Norm or leave-one-logit-channel-out
telemetry cannot establish a route's net contribution through recurrent
dynamics. Wave41 introduces a paired native ablation atlas as the prerequisite
for any reliability calibration.

The new probe lives outside the runtime in
[`tools/probes/causal_context_atlas.py`](../../tools/probes/causal_context_atlas.py).
It calls the existing `Flat.teacher_forced_likelihood` seam, not a surrogate
readout. It does not alter production context, adaptive coefficients, weights,
or release policy. Transient physical trajectories may differ; persistent
physiology and memory must be restored.

## Experimental contract

- Only an actual, exclusively paused, disposable Flat recipient is accepted.
  The caller must supply its trusted exact private anchor receipt and file.
  Run the existing native anchor preflight and verify exact runtime/device
  equality after token preparation, before and after each arm (including
  exceptions), and after analysis. Do not rewind a living original.
- Fixed complete registered reference plus EOS, same starting state and RNG
  for every arm. Require full configured language windows. Validate the
  actual measured physical clock and per-position chronological tick receipts;
  prefill is included in total physical cost. No invented event receipt.
- Default arms: intact baseline, four singles, six pairs (11 arms).
  Optional syntax is available; adding it increases the number of arms to 16.
  Interventions operate via existing switches:

  | Route | Actual switch | Caveat |
  |---|---|---|
  | readout | `readout_basal/core/swr/bank=True` | coordinated readout-family removal; SWR can also affect apical replay |
  | episodic | `hippo_pool=True` | upstream memory/novelty and TDR may change |
  | TDR | `use_tdr=False` | candidate addressing/distribution can change |
  | CA3 | `ca3=True` | removes CA3 apical contribution |
  | syntax | `ba44=True` | optional syntax route |

  These are **total route effects**, not isolated component gains. Pair
  interactions describe the interventions at the intact operating point,
  not a decomposition of all recurrent interactions.
- Content and EOS are separate. Report attempted/eventful/correct counts,
  event coverage, conditional top-1 and NLL, correct per attempt and native
  eventful candidate misses. Preserve the native candidate-miss penalty;
  TDR's support changes are part of the total intervention. Eventless decisions
  have no NLL and no correctness label. Report lost/gained events independently.
- For a single, report ΔNLL = NLL(disabled) − NLL(intact), *only* for aligned
  positions eventful in both arms. Positive means disabling raised loss on
  that support. For a pair report NLL(AB) − NLL(A) − NLL(B) + NLL(intact) only
  on the common four-arm eventful support. Always expose counts; a missing
  common support yields null, not zero. Count tick differences and exact
  per-position tick-schedule matches; no implicit matched-cost claim.
- Pin case and full runtime/source/tokenizer digests, verify arm completeness,
  targets, clocks and restoration. Report per-family, per-split and overall data.
  Offline analysis accepts caller-provided records; their provenance is not
  independently proven by a digest. Native capture supplies the checked
  receipts. Raw prompts are not returned; token IDs/digests and private anchor
  metadata still require private handling.
- Cases must have explicit train/development family assignments from an
  independent corpus manifest. Reserve is forbidden. Families cannot cross
  splits; identical native prompt token sequences cannot be assigned to different
  families. Semantic family grouping remains the corpus author’s responsibility. The initial hypothesis screen is train-only, requires at least
  three families by default, full common content-event coverage in every
  train family and consistent sign outside a positive NLL margin. It returns
  only hypotheses (retain route, candidate for bounded gain experiment,
  inconclusive). No online gain, target token injection, or learned gate.
- Default bounds: eight cases, 512 positions across all arms including EOS,
  8192 physical ticks including all prefill, 300 seconds. Tick/time checks
  are cooperative at arm boundaries; use `tools/limited_run.py` for the
  repository's hard external Windows limits. No partial report on failure.

## How to run

From an existing actual disposable recipient and an independent pre-split
corpus case (not the master):

```python
from ziwago.organism.trace_anchor import save_trace_anchor
from tools.probes.causal_context_atlas import ContextCase, capture_native_context_atlas

# core, private_path, training_case are supplied by the experiment operator.
# The path must not exist, and its directory must be private.
anchor = save_trace_anchor(core, private_path)
result = capture_native_context_atlas(
    core,
    [ContextCase(training_case.case_id, training_case.family_id,
                 training_case.prompt, training_case.response, "train")],
    anchor_path=private_path, anchor_receipt=anchor, disposable=True,
    routes=("episodic", "tdr"), max_cases=1, max_positions=64,
    max_physical_ticks=1024, max_seconds=120.,
)
# result["report"], result["records"], result["neurotrust"]
# Store locally; do not upload private anchors or transcript-derived records.
```

Pure controls:
```sh
python -m unittest discover -s tests -p test_wave41_context_atlas.py -v
```

Actual tiny Flat CPU integration (requires native dependencies):
```sh
python -m pytest -q tests/test_wave41_native_context_atlas.py
```

Fixtures exercise the contracts, not actual language learning. The actual
native teacher-forced protocol is not free generation: prefix follows the
reference, and this assay establishes neither production-route parity nor
freely generated quality, semantic EOS across acceptable alternatives, or
retention of existing skills.

## Next stages (not implemented)

1. Execute a bounded atlas on independent family-split cases at a verified
   disposable representative checkpoint. Record negative and null outcomes.
2. **Wave42 / NeuroTrust**: only after this evidence, design bounded candidate
   source-gain experiments that preserve route semantics, use train/development
   separation, and include a held-out evaluation exactly once. Require EOS,
   free generation, physiological cost, replay/retention, and rollback gates.
3. **Wave43:** a closed-loop education controller using honest observed failure,
   independent task families and bounded intervention windows.
4. **Wave44:** evidence-qualified replay/three-factor plasticity, compare
   matched-cost runs and retain previously learned behavior.
5. **Wave45:** optimize only measured hot paths; compare exact event, clock,
   state and output parity, then throughput and memory.
