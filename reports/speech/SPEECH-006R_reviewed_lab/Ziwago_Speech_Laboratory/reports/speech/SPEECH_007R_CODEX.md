# SPEECH-007R — Minimal Unified Forward / Exact Replay

**Architecture decision:** SPEECH-007 is PARTIAL/BLOCKED_A2. One new model-job authorization for the **existing separate reviewed laboratory**; not SPEECH-008, not a production patch. No additional job even on failure. This supersedes the old Job A orchestration, not the underlying research plan. Job B is deferred; no recovery, no C48 training, no checkpoint restore in this slot.

## Corrected S007 evidence

Both A1 `_language_token_components / enter` events are present in attempt2/route_controls_attempt2.jsonl. q tensor descriptor including exact SHA matches; prefix=[]; position=0; selected-tensor and RNG fingerprints match. Runtime and physiology fingerprints differ. Both query ticks have matching raw spikes, continuous Mesh activity, final source IDs and winner proposal IDs. Tick 1: 64 real spikes, 32 zonal winners; tick 2: 0 real spikes, 32 recurrent winners. Reported false q/prefix/position values were a missing-return artifact, not measured inequality. There is NO completed forward output in S007. Reward before query is measured, not a proven cause of lost speech.

## Deliverable

Use the supplied narrow `run_speech007r.py`, `launch_speech007r.py`, helpers and tests. Put these files under `reports/speech/SPEECH-007R/` in the same separate reviewed lab root used in S007. No changes inside `ziwago/`. Do not replace the live model architecture, source manifest, BA44 resources or old evidence. Do not copy this over the production tree. The new runner is a diagnostic prototype tested with mocks, not a live-validated runtime implementation.

### Before the sole model job

1. Verify 144 pinned Python sources (not zero-file vacuous success), exact BA44 hashes, synthetic dataset hash, and current lab fixture/import closure. The launcher preflight checks these. Check the `SPEECH-005/run_state_route.py` API, current `flat.py` `_language_token_components` argument names and 4-value return, `SpikingLanguageLoop.step` signature/return and `IntegratedOrganism.present` signature. Do not import model outside protected job. If signatures differ, adapt only the diagnostic adapter before launch; record diff and pure/mock tests. No arbitrary serializer, no `repr` or `default=str` for live callbacks; no monkey patch to core behavior other than the explicit isolated interventions.
2. From lab root run:
   ```powershell
   python -m unittest discover -s reports/speech/SPEECH-007R -p "test_*.py" -v
   python -m py_compile reports/speech/SPEECH-007R/run_speech007r.py reports/speech/SPEECH-007R/launch_speech007r.py
   ```
   Preserve test output. Verify the current S007 Windows limiter supports `--min-cap-bytes`, enforces 55/40/40, Job Object kill on close; the old portable limiter may not have this flag. If not, stop before launch. Do not remove the flag or implement a permissive fallback. Verify launcher external watchdog and one-slot ledger. A failed gate does not authorize raising limits.
3. Run **once**:
   ```powershell
   python reports/speech/SPEECH-007R/launch_speech007r.py
   ```
   Existing policy: CPU-only, one Torch thread, 55% total RAM / 40% available / 40% CPU; cap >=2,000,000,000 bytes; 112 s internal boundary / 120 s outer watchdog. Ledger refuses re-run. Stop if resources insufficient. No CUDA, no real corpus, no production weights. Any new file name must not be used to circumvent slot accounting.

## Experimental protocol

- C0 seed 20261206, case ho_8_9_10, known existing tiny fixture, no TDR/n-gram/recovery windows, refractory-aware mechanism default OFF. Train wrapper use held-out case only as a **diagnostic forward**, abort before supervised SLL credit and discard state; never count it as held-out learning evidence.
- Native capture at token position 0 for train and teacher: persist ENTRY first (q, prefix, position, state/RNG/selected weight hashes). Call original component with one narrow SLL step observer and present observer. Do not serialize `cortical_step` callback, closure, runtime objects, arbitrary kwargs or snapshots. The source branch selects `spiking` when auxiliary heads on, `mesh_decoder` otherwise. Require raw SLL score equality and ordered vocab equality. Store actual frame arrays as exact dtype/shape/bytes digests, real zone spike counts, zonal/recurrent Mesh counts, L5, temporal features and event flag. Abort native wrapper after physical forward and before target credit. Require `learn=False`, target_token=None in SLL step, guard SLL.learn, unchanged total_updates. This is not a prohibition on all native local physiological plasticity in the train route. Roll back each branch with the existing S005 inventory and disclose partial inventory coverage.
- A1 matched q, prefix and position are mandatory. Do not assert full-state parity: native wrapper state may differ as measured. Persist native results and input comparison separately. A failure at any later stage must retain preceding ENTRY/FORWARD records.
- A2 exact replay: restore captured train pre-component state+RNG, replay twice, compare native/replays on selected evidence, including frame source/raster digests, actual SLL input, features, scores, ordered vocabulary, ticks, and post fingerprints. Use teacher-forced position 1 as a separately specified positive eventful control, replay its exact pre-component snapshot, require matching eventful output and post fingerprints. If native positive control is eventless or equality fails, record failure; do not shop for a different position. No factors without both gates. Exactness applies only to recorded fingerprints/fields, not uninspected Python state or all RNGs. The positive control is a diagnostic case, not evidence of speech.
- Only after A2 gate: one isolated training_active flip at the exact train pre-component snapshot (verify effective flag changed), then one train wrapper `training_reward` bypass with numeric RPE 0.0 from C0. This latter intervention is **composite**, not isolated dopamine, and may alter downstream state. Require same q/prefix/position; if mismatch, no matched-input causal conclusion. Separate physical-output differences from the intervention flag itself. If no physical change, report null effect for this specific state, not for all organism states. Do not extend to dwell, cortical flags or additional seeds in this slot.

## Evidence and gate

Send `SPEECH-007R_evidence.zip` with output/route.jsonl, ledger, preflight, resource/watchdog logs, pure tests, manifest and brief REPORT. Include failed stage/exception and earlier preserved records on failure. No runtime snapshots, `.pt`, corpus or personal data. No production changes. No retries. Verify code/source hashes after; report any deviation. The launcher has not been live-tested in the architect Linux environment (Windows-specific). Preserve G0 full-checkpoint blocked/not evaluated.

A2 PASS only if native and replay exact captured data including post fingerprints, positive control genuinely eventful, no supervised credit before boundary, successful rollback. A3 measurements are evidence only, not acceptance of Unified Neural Forward as architecture. If resource or runtime compatibility blocks, stop and send evidence; do not spend new budget repeating serialization debugging. Next decision belongs to architecture review: choose targeted forward patch only if physical effect is demonstrated; otherwise move to independent G3 proof of learnability (local credit reference) and keep physiology recovery as a parallel separate problem.
