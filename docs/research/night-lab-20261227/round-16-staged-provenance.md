# Round 16 — staged artifact provenance across actual native callbacks

Baseline `0c79da9d3798c06abfe514c7b555b0cef2665e96`. Tiny real Flat native owner, CPU PyTorch 2.6.0+cpu. Stage-only boundary, no live release, checkpoint/trainer/main/GPU changes. E5/I5/C2/R1 = 16.

## Reproduced defects

The single-slot stage and trial validated the caller's mutable export and candidate dictionaries initially and verified them again after rollback. Only the acceptance plan itself was pinned over evaluator callbacks. However, a replacement valid artifact rehashed against its own current contents does not have the same identity as the artifact with which evaluation began. Native staged weights had already been materialized from the initial payload, while report fields were read from caller-owned objects later.

The offline probe loads the exact pinned prior trainer_handoff source into a temporary namespace and runs it against the current disposable tiny native owner. Both compared methods share the same current source fingerprint; this is a controlled method A/B, not a bypass of actual runtime source checks. The actual probe performs real integrated physical ticks with native source state. Existing constant protocol scores in the adverse cases are test instruments, not evidence of learned language.

| Callback mutation (otherwise well-formed rehashed artifact) | Prior result | Candidate |
|---|---|---|
| First baseline probe substitutes normalized projector and both payload digests | PASS, candidate different from request | Reject at probe 1, before stage |
| First endpoint substitutes and rehashes normalized projector | PASS, report can label uninstalled payload | Reject at probe 4 |
| Final endpoint substitutes and rehashes normalized projector | PASS, same misattribution | Reject at probe 10 |
| First warmup substitutes and rehashes normalized projector | PASS, same misattribution | Reject after warmup 1/probe 6 |
| First warmup changes declared pretrain duration and learning-rule manifest | PASS x=1, actual cost gate bypass | Reject after warmup 1/probe 6 |
| First endpoint changes export plan SHA and recomputes source-export/candidate plan SHA | PASS, unrelated plan digest reported | Reject at probe 4 |

The cost case uses the existing real native corridor fixture that needs exactly one settling tick (x=1) and a frozen maximum cost ratio of 1e-8. Replacing the reported pretrain time 10 s with 1e10 s after warmup made the prior trial PASS, measured ratio 3.37929e-12. With no mutation, the prior and candidate both REJECTED_STAGED_GATES, x=1 and cost_gate_pass=False (actual wall ratios .0155304/.00321003 on a contended host). The corrected artifact-drift case rejects before any cost acceptance report. These timings are operational receipts, not an acceleration comparison.

In all six prior trials 12 actual native case probes and both warmup callbacks completed, and original runtime state was restored; the failure was acceptance provenance. In the new path the first mutated callback is rejected, **all six original raw runtime digests exactly restored**.

There is a separate, more serious direct-stage rollback issue: a body changes caller export `slot_id` from decoder to Mesh. The prior finally block reacquires the mutable caller-selected address, attempts to restore incompatible backup keys and raises KeyError('zone_connection_weights') **leaving the actual staged decoder weights installed**. The fixture's original and post-exception full SHA differ. The corrected finally always restores the originally pinned slot, independently verifies full original state/slot/non-slot bytes, and then reports the artifact integrity error. This is measured in a disposable native fixture, not a claim that a real live G3 was damaged.

## Minimal integrity fix

1. Capture exact typed digests for complete export and candidate before the stage and trial. In the trial, verify the independently pinned plan and both artifact digests after every native case probe and each completed warmup callback, and before report/return. The raw warmup callback timing is measured first, then the digest checks execute **outside** measured warmup wall-cost intervals and before receipt validation.
2. Stage pins the slot address, original full/non-slot hashes, runtime version and actual installed payload hash before yield; verifies caller artifact identity after install. Always use that fixed address to reacquire the original owner after evaluation and restore its backup. When caller artifacts differ or become unhashable, verify the saved actual original full and non-slot runtime digests plus restored module SHA independently of those mutable artifacts. A true non-slot rollback failure takes precedence over an artifact-only mismatch; it must not be reported as merely modified metadata.
3. Stage receipt adds actual installed-payload SHA and the full source-export/candidate artifact SHA. Trial report derives the payload identity from the installed receipt and uses captured original runtime/plan/pretrain declarations and the original full artifact SHA. All existing full runtime and source verification remain.

This is not a new physics or learning policy. It adds repeated read-only hashing of the supplied module artifacts at the diagnostic callback boundary (no additional giant snapshot copies). Overhead is separate from physical warmup cost; no performance improvement claimed. Callbacks still must be trusted independent evaluators, exclusive disposable owner, no arbitrary runtime mutation. The patch detects durable evidence drift observed at callback boundaries; it is not a sandbox against malicious callback code and does not attest hidden training data or transient mutations restored inside a callback. Out-of-contract physical mutation that is not restored is explicitly reported, rather than automatically claiming a successful full rollback.

## Reproduction

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round16_staged_provenance.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_16_staged_provenance.py tests/test_nightlab_14_module_handoff.py tests/test_trainer_handoff.py tests/test_wave29_handoff_evidence.py tests/test_wave39_native_handoff.py
```

Final frozen-source targeted regression: **62 passed**, including 15 new tests, one unrelated pytest deprecation warning, 105.43 s. The actual ordinary no-drift report/physical parity SHA (wall times and additive provenance fields excluded only) is exactly `d3ed21f18fef15de941278b96df41f058657f4668c0629e5e1bfc017beac317d` for prior and candidate; newly reported actual installed payload/full input artifact pins independently match original candidate/export inputs.

Actual evidence JSON records initial and replacement artifact digests, actual owner SHA at each native physical case probe, physical clock and original/after rollback hashes. Ordinary no-drift control compares original actual endpoint logits, token choices, physical tick traces, gate outputs and stage SHA under precisely identical original native ownership, excluding only time measurements and additive provenance fields.
