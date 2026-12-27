# Wave43 — bounded observation-driven self-education

**Scope:** actual native diagnosis, deterministic curriculum, optional detached
decoder proposal and matched train re-observation. No automatic live learning,
candidate installation, autonomous web/content acquisition or release.
Wave42 CI [#203](https://github.com/GitMaxer/lane1beta/actions/runs/52118826583)
passed: 2,882 CPU contract and 1,006 Night Lab native tests (8 skipped,
36 subtests passed); these results do not prove improvement on a full organism.

## Contract and motivation

A low logit score and a missing physical event are different failure modes.
Optimizing a synthetic score for an eventless position would teach the wrong
system. The new [self_education.py](../../tools/probes/self_education.py) reuses
the Wave41 native atlas, its train-only NeuroTrust hypotheses, the compiled
TRACE-FIRST corpus, the existing `select_curriculum` algorithm, and optionally
the existing `fit_trace_first` trainer. No Flat runtime code or checkpoint
schema changes are required.

### 1. Observe instead of guessing

- Provide an actual, exclusively paused, disposable recipient and its exact
  private anchor. Pin the compiled corpus record SHA-256 independently before
  use. Verify the complete manifest digest, tokenizer/EOS, exact prompt IDs,
  connected component (family) identities and split/lineage disjointness.
- Select an explicit train-only diagnostic shortlist, or a deterministic
  family-balanced shortlist within the all-arm position budget. Leave a
  different unambiguous train sibling in a family where possible. Shortlists
  are bounded, not representative random samples; count unassessed families.
- Capture the baseline and native single route interventions (optional pairs)
  through Wave41 at an identical anchor. Check complete canonical content and
  EOS receipts, event flags, physical tick chronology and rollback. Validate
  exact compiled record IDs, stimulus digest and target IDs against receipts.
  Route differences are total intervention effects, not isolated module faults.
- Source competence is a hypothesis, not a deployed NeuroTrust gain. No
  development-side gain selection or prior dev results enter the scheduler.

### 2. Route the deficits

| Observation on diagnostic train family | Action |
|---|---|
| Incomplete content or EOS event coverage | Diagnose coverage, no weight fit for family |
| Multiple acceptable canonical alternatives | Resolve label ambiguity; no canonical-only learning decision |
| Fully observed but wrong content or canonical EOS, or sufficiently high native NLL | Prioritize practice |
| No measured deficit | Abstain |

Thresholds 1.0 content and EOS NLL are explicit, configurable exploratory
defaults, not calibrated evidence. EOS is measured at the canonical reference
stop, not independent free-generation semantic stop/continue. Never invent
eventless scores or turn them into supervised error samples. Keep raw
denominators, conditional NLL, correctness, candidate misses and per-route
paired coverage/delta NLL in the report.

### 3. Schedule independent authored practice

Use new, unprobed, single-acceptable train records from **diagnosed eligible
connected components** only. The pool is deterministically round-robin bounded
by families; no automatic generation of answer labels. Feature sketches
include observed family content/EOS error and bounded NLL, plus route delta
and availability. These are scheduling features, never native afferents
or extra trainer inputs. The existing Sherman–Morrison greedy logdet selector
uses them and actual scored-position cost (content + EOS), with an independent
budget/family cap. This is not a globally optimal curriculum or a proof that
tasks generalize. Report available/shortlisted/selected counts, exact keys,
cost and family coverage, including all abstentions.

### 4. Optional detached fit

Without an explicit `TraceFitConfig`, stop at the plan. With it, enforce
`scope="decoder_only"`, raw-text inputs and one epoch, a separate dev
split, clamp training positions to the selected task cost and dev positions
to the declared cap, and verify chosen records' encodings against the actual
recipient. Run actual TRACE-FIRST on the same paused anchor using the frozen
candidate list and selection options. Check exact selected-key receipt, native
clock/state, actual eventful update positions, source bundle identity and
that changed slots are a subset of `decoder_sll`. Return a private uninstalled
candidate only on a real changed-slot proposal; a no-learning-update or
no-changed-slot result is negative, not success. Unexpected failures are
not swallowed. TRACE-FIRST training and its dev metric are grouped,
low-fidelity approximations, not native learned behavior. Independent
development evaluation is not used to select tasks or authorize release.
Reserve records' identities are checked for corpus integrity, but no reserve
examples are evaluated or used for practice.

### 5. Re-observe rather than repeat indefinitely

`review_education_feedback` compares matched train observations on exactly the
same cases, corpus and runtime source/tokenizer. Anchors may differ: results
are descriptive, not causal proof of learning. Keep common-eventful content
and EOS deltas, lost/gained events, physical ticks and recommendation:
diagnose changed/incomplete coverage, hold and review regression, reassess
remaining deficit after observed improvement, or stop repeating an
unproductive cycle. Margin defaults to 0.01 NLL. No automatic next fit;
independent native acceptance, free-generation, retention and plasticity
remain mandatory and are outside Wave43.

## Example

```python
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.cortex.trace_first_trainer import TraceFitConfig
from tools.probes.self_education import EducationPolicy, run_self_education_cycle

# core = actual exclusively paused disposable Flat, not master.
# corpus = independently compiled train/dev/reserve corpus.
# pinned_sha = independently recorded corpus records_sha256.
anchor = save_trace_anchor(core, private_path)
result = run_self_education_cycle(
    core, corpus, expected_corpus_sha256=pinned_sha,
    anchor_path=private_path, anchor_receipt=anchor, disposable=True,
    policy=EducationPolicy(max_diagnostic_cases=8,
        max_diagnostic_positions=512, max_physical_ticks=8192,
        fit_position_budget=128, max_development_positions=128,
        max_seconds=300.),
    # Omit fit_config for diagnosis/plan only:
    fit_config=TraceFitConfig(scope="decoder_only", annotated_input=False,
        epochs=1, max_positions=128, max_dev_positions=128, max_seconds=60.),
)
# Keep all case-derived records, source export and candidate private.
# No live installation. A candidate is NOT_ACCEPTED; use an independent
# native acceptance plan (including retention), never infer acceptance.
```

All measured native tick and position budgets include every diagnostic arm
and prefill ticks. The shared wall-clock check is cooperative; the existing
trainer limits its fitting loop separately. For substantial real experiments,
use the Windows hard external runner `tools/limited_run.py` as required by
AGENTS. No master or private artifacts uploaded.

## Verification

```sh
python -m unittest discover -s tests -p test_wave43_self_education.py -v
python -m pytest -q tests/test_wave43_native_self_education.py
```

Deterministic tests cover exact corpus/receipt alignment, no split leakage,
eventless and ambiguous abstention, deterministic real selector, feedback,
budget/selection invariants, and the optional fit adapter via a mock.
CI has actual tiny Flat observation-to-curriculum/optional-fit coverage and
a separate explicitly simulated receipt to actual detached trainer control.
Neither a tiny fixture nor a low-fidelity fit demonstrates the representative
organism's improved cognition. Wave44 should next address evidence-qualified
replay and memory retention, not turn this detached candidate into a release.
