# Round 06 — native speech observation and role-pooling identifiability

Baseline `cb16ef339b45f43fb7a0eda2b58cb0411b7a8ccd`; disposable 3×128 Integrated CPU fixtures (PyTorch 2.6.0). No G3, GPU, official trainer, learned checkpoint, or shared `x_ff` changes. Scores `2E+2I−C−2R`, each dimension 0–5.

## A. Native receipt admission before decoder observation — score 14

E5 I4 C2 R1. `CoincidenceLanguageLoop.cortical_features` previously called its mutating parent before validating grounding. A forged silent/positive destination receipt could appear eventful, and rejected malformed raster/role input could alter `last_*` state before failing. The concrete native `ZoneEventFrame` now requires real dense finite compatible tensors, exact population/width, strictly increasing nonnegative integer clocks, consistent chemistry clock, distinct active identities, binary raster, nonnegative finite routing, no inactive evidence, exact activity/silence consistency, and same-tick active positively routed support for zonal winners. Optional raw winner proposal must agree on final zonal winners; recurrence and silence still contribute no new cortical transmitter. Overflowing pooled result fails before decoder observation. Destination-level connectivity remains the existing independent capture check, not inferred from source-level evidence. Legacy duck-typed diagnostic rows retain their historical arithmetic contract and do not constitute authenticated physical receipts.

Role trace admission is similarly before the parent observation: finite, real, dense nonnegative and exactly 8×256 (or flattened 2048), with representable pooled FP32 bins. The rejection boundary is decoder observation state for that call, not full physical presentation rollback or `predict`'s pending-credit bookkeeping: tests intentionally disable learning. No new gaps-as-silence semantics; missing physical ticks remain a separate unresolved contract.

Actual `Integrated.present` controls produce two six-tick windows, then corrupt one field of a copied receipt. Parent runtime SHA is compared exactly after rejection and a valid observation remains usable. Fourteen native adversarial receipt cases plus four bad role cases all failed the old implementation; now pass. This adds per-frame validation scans/host scalar checks; GPU latency has not been measured. Normal output representation is unchanged.

## B. Exceptional normalized role amplitude — score 11

E5 I2 C1 R1. Valid real role code scaled 1e30 on real native carrier erased all 40 binding support coordinates via FP32 norm overflow. Preserve the existing finite arithmetic path, with FP64 product/reduction fallback only when normalization norm is nonfinite. New test checks positive matching normalized direction, not merely finite zeros. This rare numerical edge does not establish typical G3 activation distribution.

## C. Fixed physical carrier: a precise role ambiguity — score 14, observation only

E4 I4 C2 R0. Actual `role_trace` on a synthetic valid sparse bundle exactly reconstructs distinct AGENT and RECIPIENT codes (80 Hamming bits), but pooled code and `token_code_to_projector_column` are bitwise equal. The current module summation (P=[I,I,\ldots,I]\in\mathbb R^{256\times2048}) has rank 256 and nullity 1792. Distinguishing a pattern after this projection is impossible for the fixed-carrier adapter when role codes differ by an element of ker(P). With a fixed nonzero support of s bins, normalization further bounds the differential dimension by s−1; that is a local conditional bound, not a global capacity estimate for the organism.

Four arms: no role trace, recovered A, recovered B, shifted pooled A. All restore the same exact anchor before each arm and after completion. Role trace is injected only after the actual physical onset window (`Integrated.present`), as an explicit exogenous diagnostic. It is not evidence that the role annotation already traveled through Cortex. Existing knowledge-pack route likewise supplies optional role trace after query preparation. No individualization of shared `x_ff`.

| Seed / c_m / FF / dwell | Physical ticks across four arms | A vs B: two positions, exact features/logits/runtime | A vs shifted pooled bins, onset binding L2 / score L2 | A vs none, continuation score L2 |
|---|---:|---|---:|---:|
|19 / 2 / .05 / 6|48|Yes|.124753 / .030218|.146318|
|73 / 1 / .05 / 6|48|Yes|.085611 / .027209|.185572|
|19 / .1 / 2 / 3|24|Yes|.142995 / .035914|.150130|

All 24 native observations eventful, all physical frames, grounded fields, and shared FF identical within anchor arms, all 3 restores exact. Role code shift changes onset binding only (positive control); when omitted on continuation, A vs shifted features/logits are exactly equal, although whole-state hashes need not match due to prior emitted score receipts. Relative to no role, adapter attenuates first128 coordinates on onset and changes continuation history/binding, so it is not innocuous auxiliary evidence. Feature blocks and raw post-step state hashes included in the JSON.

Time pooling is adaptive average over row windows, not uniform sum of physical tick evidence. For dwell6→4 bins, total row coefficients `[.5,1,.5,.5,1,.5]`; dwell3→4 `[1.5,1,1.5]` (overlap). This matters when comparing native response across dwell; report the exact tick IDs and pooling assignment before causal attribution. No interpolation or alignment of missing ticks added. Diagnose module-specific gains/alternative pooling externally on observed matched traces first; no basis/role or live decoder redesign justified here.

## Reproduction and evidence

`PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round06_speech_pooling.py` (torch threads=1). Paired baseline/candidate JSON is byte-identical across all 120 measured physical ticks each, including ordinary raw whole-state SHA, scores, frames and restore hashes, SHA256 `2f8e27aca3f237f7c57054661b1fbc055769bea7c9f6fbb2f7087ad9b43a2ce9` ([raw evidence](round-06-speech-pooling.json)). Full native fixed-carrier representation/role calibration remains unproven for G3. Dedicated tests `tests/test_nightlab_06_speech_receipt.py`: candidate 20/20, baseline 19 failed + 1 ordinary positive (18 malformed, one overflow). Broad matched supplemental suite candidate 103 passed, 15 failed; baseline 103 passed, same exact 15 failing test IDs (optional partner/scalable-credit/event tests), no regression attributed. No claim of whole-suite green.

Deferred: code inspection suggests complex provider role code can be narrowed to float before binary validation in `role_vsa._blocks`; no provider-path baseline reproduction in this round. Separate audit required. No training outcome or native generation-quality claim.
