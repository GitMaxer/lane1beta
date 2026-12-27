# Wave36 — multi-front scientific and engineering audit (2026-12-27 EET)

Base: `f0ff9fe89febb1da5936dff337390a51f6a32bdb`. Six independent directions plus integration, exact native-state comparisons and offline mathematics. No G3 or GPU execution in this wave; the separately pinned Wave27 experiment is not changed.

## Verified changes and retained limits

| Direction | Actual defect fixed / research result |
|---|---|
| [Tick restoration and planning](WAVE36_TICK_RESTORE_AND_CHECKPOINT_PLAN.md) | Malformed snapshot/RNG could partially restore live owners. Preflight + commit-failure latch and reward/credit/settlement interlock. 12/12 new regression cases failed parent then passed. Explicit restore 1.76× slower; not a hot-path change. Offline exact single-level planner 210→90 abstract bytes, not measured VRAM. |
| [Learning provenance](WAVE36_CREDIT_PROVENANCE_COMPACTION_20261227.md) | Scored frame, router and chemistry evidence and exact owner historical receipt pinned to consumption. Optional bool calcium plateau receipt reduces tensor payload 57,512→36,008 bytes (37.39%); default v1 unchanged. Version counters are not cryptographic or proof of arbitrary foreign-frame provenance. |
| [Physical integrity](WAVE36_PHYSICS_INTEGRITY.md) | Ambient FP16 could overflow before averaging; master credit in FP32, eligibility drift zero vs FP32 in controlled 64-step CPU AMP experiment. Native finite admission, row eligibility and zero-budget homeostasis, NMDA and idle-clock range fixes. |
| [Chemistry](WAVE36_CHEMISTRY_BOUNDARY_ALTERNATIVES.md) | Small but representable accumulated 2-AG/H₂S sources preserved, invalid evidence rejected before advance. 480 exact ordinary field transitions and 240 physiology/chemistry telemetry comparisons; isolated volume CPU 1.14–1.34×, other guards add small overhead. Offline no-flux versus absorbing/normalized/reflected source variants; no live boundary policy selected. |
| [Hardware](WAVE36_MIXED_AGE_WAKE_AND_RESIDENCY.md) | Group mixed-age simultaneous cold wakes by exact elapsed age. N1024 isolated CPU 1.31–2.53×, N256 fallback ~0.91×. Detect overlapping physical allocation ranges (including independent wrappers), keep production state identity. |
| [Memory](WAVE36_MEMORY_NUMERICS_AND_CHRONOLOGICAL_CANDIDATE.md) | Reject corrupt waking evidence, preserve scale-safe EC RMS, validate CA3 and pinned REM sources. Native waking20 and REM32 exact, DG2048 CPU 3.70×; guarded CA3 recall 0.76×. Offline chronologically attested candidate recovered E=3 valid transitions per four events vs native E=0 on interleaved fixture. No scheduler activation. |
| [External learning](WAVE36_LEGAL_SEQUENCE_AND_RESPONSE_SECANTS.md) | Fix extreme-logit KL and silent Adam second-moment overflow; explicit stable FP32 readout math. Opt-in exact full-vocab marginal probability over complete legal answer paths with shared prefix trie, bounded activation chunks. Native capture of independently verified alternative prefixes still required. Offline train-only response secants expose unmeasured geometry instead of certifying it. |

## Guardrails
- Retain default native rule, no new live replay schedule or chemical boundary policy.
- Experimental sequence likelihood and response calibration are external instruments; no held-out language or 30B capability claim.
- The original G3 checkpoint/weights unchanged; new executing source identity must be pinned before a new A–G preflight.
- The Wave35 hosted CI missing-SciPy collection error is corrected using independent NumPy quadrature in the reference test; verify collection with SciPy import blocked.

## Integrated identity and admission
- Runtime source SHA256: `dea00c4fc1d8ffa509ed4cf629e6c125bf4c9aa90b6f26571e84fcab7d162ec8`.
- Exact same-seed ordinary 2×32 native CPU life/training/action path compared with independently executed Wave35: **12/12 whole raw state/receipt hashes**. No projection or omission of new fields. Final raw hash `d45f538b4ba3220e6f293e06b3656c8e2bf0872bb24e9f60243b2d26c26b7f6c`; receipts archived in `wave36_native_parity_cpu.json`.
- All 5,223 tests collected with SciPy import explicitly blocked. Source/test compilation passed. The full selected gate is separate from collection; neither of these is a G3 validation.
- First integration run caught a new nested evaluation-wrapper regression from the split waking EC helper: positional learn was supplied twice. The helper is now keyword-only for the learning/salience flags, verified on the existing real nested tick observer and all new memory regressions (37/37). The full final gate and whole-state parity were restarted against the corrected source.
- Final selected CI gate, with SciPy import blocked: **2264 passed, 3 skipped, 15 subtests passed** in 253.06 s, 180 entries, 2267 selected test cases, PyTorch 2.16.0+cpu. The 3 skipped cases are accelerator-dependent. All 167 new selected cases executed successfully. Full collection count 5223; not a claim all collected tests executed.
