# NeuroTrust Waves41–50 selective review (2026-12-27)

Source `research/wave41-neurotrust-causal-atlas` at
`ebaf5eb90756c6328ff7a7bde9678f0dadc6ba75`, reviewed against main
`1a055539cb67f38c68f983d349c4dc9464847e33`. The branch is 15 commits
ahead, 2 behind. Its exact [Tests CI](https://github.com/GitMaxer/lane1beta/actions/runs/52165296061/job/161307458961)
reported 2,961 CPU contracts, 8 skipped, 43 subtests and 1,006 Night Lab
native tests passing; [syntax CI](https://github.com/GitMaxer/lane1beta/actions/runs/52165296065)
also passed. These are engineering rather than learning gates.

## Selected

- [Wave41 causal context atlas](WAVE41_CAUSAL_CONTEXT_ATLAS.md):
  paired route/factorial measurements through the already-existing native
  teacher-forced seam, exact disposable anchor restoration, separated content
  and EOS and common-event support. Offline caller-provided data are not
  independently authenticated. Results are hypotheses, never gains or release.
- [Wave43 observation-driven education](WAVE43_SELF_EDUCATION.md):
  bounded family-balanced train diagnostics, refuse label ambiguity or
  eventless positions, deterministic distinct train curriculum, optional
  one-epoch raw decoder-only detached proposal and explicit re-observation.
  No installation or release; a detached fit is NOT_ACCEPTED and its
  actual native tick count is zero. This uses the existing TRACE-FIRST API,
  not a replacement for the separate Wave28b runner.

Both modules, four focused test files and the two archival reports are
copied from the exact research head. No production imports, runtime
`ziwago/`, training, checkpoint schema, configuration or default changes.

On exact main-based local CPU checkout, 18 focused tests + 17 subtests
passed (5.56 s); a combined run including original Fisher, TRACE-FIRST,
native EOS lens and generation rollback regression tests passed 33 tests
+ 17 subtests (10.01 s). Commands:

```sh
python -m pytest -q tests/test_wave41_context_atlas.py tests/test_wave41_native_context_atlas.py tests/test_wave43_self_education.py tests/test_wave43_native_self_education.py
python -m pytest -q tests/test_wave41_context_atlas.py tests/test_wave41_native_context_atlas.py tests/test_wave43_self_education.py tests/test_wave43_native_self_education.py tests/test_v21_local_fisher.py tests/test_trace_first_trainer.py tests/test_wave39_native_eos_lens.py tests/test_wave34_native_generation_rollback.py
```

Actual native tiny capture and rollback, and a real detached fit on a
controlled diagnostic receipt, are covered. No G3, GPU, full-vocabulary
language or retention qualification. The historical Wave41/43 reports
describe their source branches, not changes to production main.

## Deferred / overlapping

- Wave42 source gain modifies *native* cue weighting; no gain is selected
  or installed here. Wave41's route-total effect is not independent
  gain identification. Require an exact full candidate, independent-family
  gain/heldout and free-generation/retention gates before activation.
- Waves44–48 replay: six files are already byte-identical in PR #19
  `d294eca2f60f34e892a738390b01f4b366595cc5`: `tools/probes/eos_diagnostics.py`
  and `ziwago/scco/replay_{allocation,balance,homeostasis,qualification,resilience}.py`.
  Do not repeat their ports. Other runtime allocation/cadence hooks are
  deferred. The Wave47/48 sequential native tiny studies are
  INCONCLUSIVE_BASELINE: no known-correct protected cases, training receipts
  and weights differ in stage two. Wave50's separate capacity pressure
  demonstrates bounded representation tradeoff, not retention: at capacity
  32, the control retained 32 receipts from the dominant priority class;
  allocation retained 31 fresh + 1 carried under both extreme priority
  orders and matched 72 physical ticks.
- Wave49 seven-arm native causal recall: all four cases wrong in each
  arm; beam width two avoids initial EOS but no exact recall, with 32
  executed ticks vs 16 baseline. Capacity 4 has pressure but baseline
  inconclusive, 8/16/32 lacked pressure in this experiment.
- Wave50 same-scene context pair, four arms at both native and engineered
  thresholds: all eight arms have 0/2 correct train onsets, 0/2 exact train
  and 0/2 exact protected despite all 12 content and four EOS training
  positions scored. Dendritic arms activate readout/TDR; token balancing
  damps 4–5 content positions and zero EOS positions. No evidence that this
  mechanism restored discrimination or successfully damped EOS. Keep
  recall-probe/token-balance runtime hooks and training policies in research.
  For follow-up, measure both signed opposing role margins, first eventful
  native reads, full-vocabulary rank and EOS separately; question-only
  control and held-out lexical families, fixed physical opportunities.
