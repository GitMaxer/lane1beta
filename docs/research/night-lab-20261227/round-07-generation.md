# Round 07 — Independent native free-generation receipt integrity

**Pinned source:** `97aa3a3` (cumulative Round06 baseline). Scope: only `ziwago/evaluation/native_generation_probe.py`, tests, and an offline evidence script. No Flat, native SLL/EOS objective, training, weights/checkpoints, live physics, main or GPU changes.

## Reproduced defect

On the real reduced Flat fixture, prompt `What neurons`, native one-beam/no-release/no-recovery run:

- 4 actual physical ticks (2 prompt/prefill + 2 native distribution).
- Full registered 32-token vocabulary, position 0, no physical Mesh event, finish `no_mesh_event`.
- Empty selected surface, empty decision IDs, and empty native decoded response. Exact runtime SHA restored.

With **only** the returned `pure_weight_generated_response` replaced by `Answer`, leaving every genuine decision, surface and raw event field unchanged, historical `score_raw_generation` awards `content_exact=True` against accepted `Answer`. This is a concrete diagnostic integrity hole, not improved generation. Related holes: copied ledger position/prefix, raw EOS rank and probability, actual frame clock, decision branch and finish reason were not bound to independent observations; a returned invalid-distribution status could be counted as silence.

## Fix in the actual native diagnostic entry point

The existing temporary distribution observer already sees raw tokens/logits before the copied beam trace is returned. Its strict mode now independently records a compact receipt outside the organism runtime tree:

1. Exact native call position and prefix, native ordered registered vocabulary hash and EOS identity, actual returned token order, independently observed event flag, native argmax and scalar raw EOS rank/probability/margin. A legitimate eventless distribution still has finite full-vocabulary logits; an invalid, missing, nonfinite or contradictory distribution is a failure, never an eventless observation.
2. Actual physical clock before/after each distribution and the contiguous tick IDs of returned native frames. Duplicate/missing, false, stale or overlapping physical receipts fail.
3. Post-execution comparison binds the copied selected-trajectory rows to those independent observations, the exact selected raw token, committed decision flag/status, branch prefix and per-row surface IDs. A native EOS or no-event is terminal; otherwise the actual native positional/token budget must be exhausted.
4. Context/policy verification: exact stimulus, single segment, no legacy ngrams, no extra recovery/release, and consistent completion flags.
5. The final returned surface ID list is decoded **as one sequence using the native decoder**, so split UTF-8 bytes are not independently decoded or repaired. The score is admitted only if the returned text exactly equals the native decoded and stripped text.

The existing public `score_raw_generation` synthetic/legacy ledger interface keeps its original scoring behavior; it now explicitly reports `native_surface_verified=False`, because it never saw the native distribution or decoded surface. The actual `run_native_generation_probe` and ablation entry point validate independently and return `native_surface_verified=True`, ordered vocabulary SHA, observed-receipt SHA, per-decision frame clocks and accounting of distribution/prefill/inter-distribution/post-distribution physical ticks. The verifier never sees answer targets during generation; it derives content score only afterwards. No targets injected, no scores changed on valid results, and no new acceptance/release claims.

## Evidence and bounds

CPU PyTorch 2.6.0 with tiny actual Flat, fixture vocabulary 32. Genuine eventful controlled threshold path emits three decisions, each native rank validated, and has nine distribution ticks. Genuine immediate EOS control obtains a real native decoder feature in a rolled-back exploratory call, sets the isolated fixture's EOS projector direction and competing directions before taking the test anchor, and executes native generation unchanged. It produces eventful raw EOS rank 1, empty surface and **not** eventless. This is a controlled ledger test, not language progress. Native max_pos=1 with caller max_tokens=3 finishes legitimately at one decision (`token_budget`); target-blind repeated scoring preserves actual receipt hashes and generation; insufficient total tick budget rolls back and raises without a partial report.

The late tampering tests modify only the returned result after real native generation. 11 mutation scenarios cover position type, prefix, physical frame clock, rank, nonfinite probability, decision status, branch IDs, extra decision, terminal reason, event flag and release policy. Forged empty text is refused after demonstrating legacy score's false credit; an invalid distribution returned after actual native distribution raises, repeated same-owner observer restoration retains a pre-existing observer wrapper, and a late exception after genuine generation restores raw runtime SHA. These are consistency checks against independently captured owner values, not cryptographic security against hostile code changing the owner itself.

Existing evaluation_context owns reversible snapshots. This patch does not change it or add an expensive full runtime hash per G3 case by default; exact full-byte rollback is directly tested in the tiny witnesses. A full ordered-vocabulary SHA is added per case, per-row compact typed hashes, and an eventless full-vocabulary finite check/argmax (possible extra device synchronization). Eventful native_eos_row already performed the distribution finite check. G3 memory/time overhead and GPU path are not tested.

Pinned baseline module versus candidate, both run on each exact same owner with rollback before the next diagnostic: **8/8** complete existing report-field equality (excluding wall-clock seconds only) and **16/16** exact runtime SHA restorations. Two seeds (19,83) each cover silence (4 physical ticks), eventful three-decision output (11 ticks), actual one-position budget (5 ticks), and immediate EOS (5 ticks). This is 50 actual physical ticks and 12 distributions in each implementation; 100 total executed ticks, not simulated. Evidence: `round-07-generation-evidence.json`. Both eventful outputs were “not not not” (controlled fixture, not useful generation); positional limit output “not”; silence and EOS separated correctly.

## Reproduce

```bash
git show 97aa3a3:ziwago/evaluation/native_generation_probe.py > /tmp/round07-gen-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  tools/probes/nightlab_round07_generation_witness.py --baseline-source /tmp/round07-gen-baseline.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_nightlab_07_generation_receipts.py \
  tests/test_wave14_training.py::test_real_raw_generation_probe \
  tests/test_wave14_training.py::test_raw_generation_scores_content_and_eos_separately \
  tests/test_wave14_training.py::test_real_generation_ablation_restores_all_arms \
  tests/test_native_generation_protocol_seam.py tests/test_wave34_native_generation_rollback.py
```

Final actual targeted gate: **24 passed, 1 pre-existing pytest deprecation warning in 91.52 seconds** (19 new cases plus 5 existing native/ablation/rollback controls).

**Rating E/I/C/R (0–5): 5/4/2/1 = 14** (2E+2I−C−2R). Strong actual native source/returned-ledger discrepancy, high diagnostic validity impact, bounded but unprofiled GPU overhead and strict admission can expose previously unreported routes. No native learning, physical, performance or G3 claim. Retain as research diagnostic gate.
