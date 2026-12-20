# SPEECH-010 — G3.3 Sparse Causal Temporal Eligibility

## Disposition

**Status: PARTIAL / BLOCKED_HARNESS_AFTER_MODEL_INIT.** Resource preflight and all 18 pure/mock checks passed. The single permitted protected CPU job started and reached the first primary fixture, but a diagnostic assertion terminated it before a case record or candidate comparison was durably written. The one-job limit is consumed; no retry was made.

The failure is in the new lab harness, not in a production source or in the candidate algorithm. At the point of failure, the harness had completed an actual tiny CorticalSynapticMesh.integrate() replay and called actual SpikingLanguageLoop.learn() on a disposable in-memory Mesh. It then incorrectly asserted that zonal weights must remain unchanged after that call. The SLL learn path intentionally calls the existing Mesh.learn(), which updates both zonal and recurrent weights on that disposable instance. The assertion therefore rejected expected baseline learning.

Because the runner did not append per-seed checkpoints before the assertion, the transient baseline scores and weight deltas were lost when the protected process exited. They are **not** reported as measurements. The durable JSONL contains only job START and ERROR rows. No candidate-vs-legacy result was obtained.

## What ran

- Task package SHA-256: c28b771525f028a1e4d36af31d74f7dfc14a68c82186ed9533762b2803abe813; both supplied copies matched and the archive CRC passed.
- All task manifest hashes matched. The supplied offline suite passed 10/10 tests; the lab's additional pure runner tests passed 8/8. Launcher preflight recorded 18/18 total.
- Resource preflight at the actual launch: RAM total 17,111,343,104 bytes; available 7,821,496,320; computed cap 3,128,598,528 bytes (minimum 2,000,000,000). The protected limiter logged a 3.12 GB RAM cap, 40% CPU cap, and 0.98 GB peak.
- One launch attempt, exit code 1, elapsed about 6 seconds; 120-second watchdog was configured and did not trigger. CUDA was hidden (CUDA_VISIBLE_DEVICES=-1); the runner's startup check confirmed CPU tensors and uninitialized CUDA.
- The first requested fixture was seed 20261300. No seed completed its case record: primary denominator requested 12, completed 0.
- Production source hashes were unchanged before and after: Mesh 491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231; SLL ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4.
- No checkpoint was loaded, no full organism was created, no production file or physiology/event gate was changed, and the sparse candidate was not wired into Mesh.learn().

## Failure location and correction

Traceback: run_speech010.py, run_seed(), assertion "base zonal weights changed during replay". It ran **after** capture_sll_credit() had invoked the real SLL learning route. The check compared post-learning disposable Mesh weights with the pre-learning fixture and treated the expected zonal update as a failure.

The lab runner now contains a post-run correction: it snapshots initial Z/R before the SLL learning call, uses those copies for every isolated counterfactual, removes the false post-learning immutability assertion, and appends baseline/credit/trace/counterfactual checkpoints as they complete. The exact executed source is preserved separately as run_speech010_job01.py. The corrected runner passed the 18 pure/mock checks and compilation, but was **not** run against the model API because the SPEECH-010 one-job allowance had already been used.

## Not measured

The actual SLL credit comparison, sparse temporal trace against real activity, dense gradient and float64 finite differences, matched 1e-4/1e-3 R-budget NLL changes, 12 primary seeds, challenge seeds, recurrent-only gate, and zero-sensitivity control are all **NOT_RUN / NOT_RECORDED**. The offline result 112/120 remains a synthetic mathematical result; SPEECH-010 provides no confirmation or refutation on the actual SLL/Mesh route.

## Required next action

The next authorized model run should use a fresh SPEECH-010R job slot/package, copy Z/R before the disposable SLL.learn() capture, and persist the baseline and credit rows before any subsequent assertion. It must keep the same production hashes, one protected CPU job, 120-second watchdog, and current resource limits. Do not interpret this run as grounds to change the live Mesh rule.
