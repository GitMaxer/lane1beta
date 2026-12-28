# V21 — selective main receiver requalification

Research input: V20 + cross-wave audit `2ee61ccc2afc24637a63376d80ec575642367882`.
Receiver: independently published main `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f`
(2026-12-28). The receiver's native source is **unchanged**. No branch merge,
source guard repin, master checkpoint, G3, GPU or default activation.

## Why this port is deliberately selective

Main's fifth-wave teacher-prefix report prohibits teacher/free cross-path
reuse; V14–V15's older receiver evidence does not override it. Its sixth
wave adds actual TDR/DHT ancestry receipts, scalar AMP transport and
separate matched Mesh credit/hardware tests. Those are independent evidence,
not changes made here. Keep main's source and all of those gates intact.
V16 native append, V17 order memory, V18 bounded local eligibility and
V20 observed successor are now exercised as isolated probes on this
receiver. V19 live callback/SWR seed experiment is held separately pending
the receiver-specific writer/clock controls. No active vote filtering.

The staged `tools/probes/deep_research/version_ancestry.py` combines main's
read-only version binding with **actual** positive and max-winner native
vote ancestry, preserving the original native votes and diagnostics.
Selected support is NOT a reconstructed score; detached status does not
grant generation authority. Main's unmodified default vote can still
contain older/competing evidence. A selected missing owner cannot be
injected, even if a native previous-tick vote persists.

## Fresh receiver results

- 3 seeds 409/419/421: 75 actual native DHT resident appends and 363
  diagnostic queries; all 264 known expected owners already natively
  supported and selected, all 264 had expected positive/max support,
  99/99 unknown or contested abstained. 363/363 stock vote/diagnostic
  identities unchanged; **no native conflict suppression claimed**.
- 3 seeds 431/433/439: 10,482 real native hippocampal ticks;
  seven unchanged linear channels plus one antisymmetric interaction,
  equal dynamic/decay bytes. Heldout age128 native/symmetric sham 30/60,
  antisymmetric 38/60, bag 30/60. Fit chosen using train family folds
  only; not a new active native memory or general language result.
- 3 seeds 443/449/457: 72 actual local observation/delayed DA windows,
  540 native synapse clock ticks, 72 refused duplicates; 48/48 signed
  windows positive alignment, 1184/1184 eligible contacts aligned,
  masked motion zero; max noneligible spill 3.362e-5. Independent smooth
  disconnected pairs exact block-2 vs BPTT, 1024 vs 4096 trace bytes;
  dense block-2 mean cosine .8172, relative error .3991. Not native
  hard-spike gradient parity nor a wall-time/energy claim.
- 6 distinct disposable owners, 576 actual resident DHT episodes,
  240 train edges, 48 heldout later observations: signed coordinate
  feature map 24/24 exact permutation and observed native verification;
  XOR 24/24 abstain. Ridge permutation 2/24 approximate verifications,
  XOR none. Native source and target recall already available 48/48.
  No added recall ability, generated token or generalized arithmetic.
- 69 focused CPU tests (including native offline port and TDR/DHT
  ancestry), 1 upstream pytest deprecation warning. The three
  V21-specific ancestry tests cover actual native appends, capacity
  refusal, fault after actual write and full rollback/RNG, and an
  ablated current recall ID. Native `git diff HEAD -- ziwago` empty.

## Reproduce

From the research checkout with main ref available (no other checkout changes):
```sh
git worktree add --detach /tmp/lane-main-v21 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f
python tools/probes/main_requalification/stage.py /tmp/lane-main-v21
cd /tmp/lane-main-v21
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_temporal_order_bank.py tests/test_research_delayed_credit.py tests/test_research_successor_map.py tests/test_main_requalification_revision_ancestry.py tests/test_deep_research_v_offline.py tests/test_research_native_version_routes_offline.py tests/test_tdr_vote_provenance.py
python -m tools.probes.deep_research.revision_panel --seeds 409 419 421 --output-dir /tmp/v21/revisions
python tools/probes/deep_research_v_temporal_order.py --seeds 431 433 439 --calibrate-readout --output-dir /tmp/v21/temporal
python tools/probes/deep_research_v_delayed_credit.py --seeds 443 449 457 --output-dir /tmp/v21/credit
python tools/probes/deep_research_v_successor_map.py --seeds 461 463 467 --train 40 --test 8 --output-dir /tmp/v21/successor
git diff --exit-code HEAD -- ziwago
```
The stage tool refuses a non-detached, incorrect or dirty target and
does not overwrite existing files. The staged code is a candidate for
review, not publication on main. Raw observations are stored here;
no private data is included. Torch 2.6.0 CPU, NumPy 2.3.5.

## Next
V22: W39's previously analytic cascade eligibility hypothesis now needs
an actual multi-event Genesis exposure panel, equal-state exponential
comparators, train-only calibration and delayed attribution of measured
native eligibility increments. [CET preprint](https://arxiv.org/abs/2506.14598),
[online delay learning](https://arxiv.org/abs/2601.00668), and
[COLA, ICML 2026](https://proceedings.mlr.press/v306/wang26be.html) motivate
separate hypotheses, not license to claim native gradient/energy parity.
