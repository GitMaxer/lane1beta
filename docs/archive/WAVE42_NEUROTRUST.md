# Wave42 — bounded NeuroTrust source-cue calibration

**Scope:** experimental native cue gain, not a deployed reliability gate. Wave41
CI run [52117293519](https://github.com/GitMaxer/lane1beta/actions/runs/52117293519)
passed including its tiny native integration test. Wave42 starts from that
contract, but neither a representative recipient nor retention is measured here.

## Native mechanism

Four independent, complete, finite gains in [0.75, 1.25] are explicit
parameters of the read-only, traced, unablated `teacher_forced_likelihood`
probe. Default calls pass no gains and retain the original arithmetic and
telemetry. No config, checkpoint slot, automatic gate, or learned gain is
loaded. A gain trial has no route ablations and retains native TDR addressing
and retrieval. Query/prefix and syntax remain unchanged.

```text
base = norm(query) + [norm(previous) if present]
       + g_readout * norm(readout) + g_episodic * norm(episodic)
       + g_tdr * norm(tdr)
mesh_state = norm(base + g_ca3 * apical_context)
```

A missing/zero cue is omitted. CA3's native resonance amplitude is preserved;
it is not separately normalized to unit strength. The existing final
normalization and native transmission/mesh decoder remain authoritative. The
new helper, [source_reliability.py](../../ziwago/cognition/language/source_reliability.py),
never reads gold tokens or decoder logits; physical mesh dynamics may change
in a gain trial. Every explicit trial emits the requested gains, actual
post-gain cue norms, active and effective nonunit sources and a false
`decoder_logit_path` flag. The presence of an effective cue intervention is
not itself proof that a decision changed. Baseline unity follows the same
source ordering and arithmetic; the native tiny test compares default and
explicit-unity teacher-forced observations.

## Calibration protocol

[neurotrust_calibration.py](../../tools/probes/neurotrust_calibration.py)
executes a fresh train-only Wave41 single-ablation atlas at the **same**
disposable exact anchor. A route with consistent beneficial ablation evidence
nominates a +0.125 trial; a consistently adverse route nominates a -0.125
trial; inconclusive routes nominate nothing. These directions are hypotheses,
not inferred derivatives: a complete ablation changes route addressing and
downstream dynamics, unlike a cue amplitude adjustment.

1. For train only, compare explicit unity to each nominated one-route profile.
   All positions (reference plus EOS), RNG/start state, runtime source,
   tokenizer, and physical chronology are checked. After each native call,
   including failure, enforce exact rollback. A nonunit receipt with an absent
   cue cannot be used as evidence of a source intervention.
2. Within each family, require full common content **and EOS** event coverage,
   no correctness or eventful candidate-miss regression, no NLL worsening
   beyond declared tolerances, no more than 10% physical tick cost increase
   by default, and at least one effective nonunit content cue. Record failures.
   Default train minimum is three independent families. The candidate must
   improve family-macro content NLL by at least 0.01; minimize that paired
   delta on train only, using a fixed deterministic tie-break. All values are
   declared research defaults, not fitted or validated production settings.
3. Only the frozen selected profile versus unity is measured on development;
   use the same policy with at least two development families by default.
   No fallback or profile search on development. Reject duplicate family
   assignment and identical native prompt encodings across families/splits.
   Semantic family integrity remains an independent corpus responsibility.
4. Either abstain, reject, or return `DEVELOPMENT_CANDIDATE_NOT_RELEASED`.
   Always false: gate installed, release permitted, reserve evaluated.
   A development pass does **not** prove reserve generalization, free
   generation, semantic EOS on alternatives, retention or live plasticity.

Per-family details include both conditional/unconditional accuracy, native NLL,
candidate misses, coverage transitions and physical tick cost. Eventless never
means zero NLL. Offline record inspection verifies internal consistency,
not independently authenticated provenance.

The orchestration caps total positions, measured physical ticks including
prefill and wall time across atlas/train/development; the time and tick limits
are cooperative between arms. Run substantial jobs under the repository's
external Windows `tools/limited_run.py` limits. No partial result on budget
exhaustion. No master, reserve examples, or uploaded private receipt.

## Use

The caller supplies an actual, exclusively paused, disposable recipient and
independently designated train/development cases (`ContextCase`). The
Wave42 source hash differs from Wave41; create a **new** private anchor from
the compatible current runtime, never bypass source checks.

```python
from ziwago.organism.trace_anchor import save_trace_anchor
from tools.probes.neurotrust_calibration import run_neurotrust_calibration

anchor = save_trace_anchor(core, private_path)
result = run_neurotrust_calibration(
    core, train_cases, development_cases,
    anchor_path=private_path, anchor_receipt=anchor, disposable=True,
    max_cases=16, max_positions=1024, max_physical_ticks=16384,
    max_seconds=600.,
)
# Keep case-derived records and checkpoint receipts private.
# No runtime gain installation, including on a development pass.
```

Tests:
```sh
python -m unittest discover -s tests -p test_wave42_neurotrust.py -v
python -m pytest -q tests/test_wave42_native_neurotrust.py
```

The deterministic controls exercise guards and orchestration, not biological
or linguistic improvement. The actual CPU controls check pre-Mesh cue
scaling/CA3 resonance, missing cue behavior, unity native parity and exact
rollback. They run in CI with native dependencies.

## Next experimental gates

Before any persistent NeuroTrust deployment: representative exact-anchor
train/development capture, then independent reserve/freely generated quality
and EOS, retention, physiological cost, and natively qualified gain
admission with rollback. Repeated development tuning is not a reserve
evaluation. Wave43 can use measured family-level failure with independently
authored tasks; it must not use untouched reserve outcomes as training signal.
