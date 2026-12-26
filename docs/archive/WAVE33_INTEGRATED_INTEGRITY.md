# Wave33 — integrated owner, credit admission and physical evidence

Baseline `2f5e76a25d0b5820d60088ec9c6dff0ae8742549` (Wave32 plus a
docs-only cleanup). Actual small CPU native fixtures; no G3 checkpoint, CUDA
execution, release of experimental mechanisms or training run.

## Reproduced failures and boundaries

1. **Replay credit admission**: a full one-entry cortical replay queue,
   actual hippocampal state and malformed saved EC address. The baseline
   raised ValueError after evicting an existing entry and publishing meta
   credit: full runtime SHA changed, eviction count 1. Prepare local replay
   data first; publish only after episodic call returns (ordinary false
   admission still publishes a valid cortical credit). Reject nonfinite or
   wrong-width cue, invalid/duplicate cortical IDs, nonfinite priorities or
   afferents. An exception in an external owner is not a generally atomic
   transaction; this protects the local replay ledger and receipts.
   Actual repeated native witness: SHA unchanged, eviction count 0.
2. **Reward**: direct NaN training quality poisoned reward baseline before
   the physiology owner rejected the RPE. Validate quality/baseline and
   candidate arithmetic; call physiology admission before baseline/counter
   publication. Before/after SHA now exact, baseline 0.0. No new reward rule.
3. **Dwell planning**: NaN zone ATP was silently mapped to mean 0 by Python
   max, allowing an invented physical cost. Reject invalid ATP, DA and
   arithmetic/configuration evidence before emitting a budget. CUDA ATP
   finite predicate and mean use one packed transfer (not measured on CUDA).
   Normal marginal-gain and cost equations retained.
4. **Next-tick load receipt**: invalid calcium or current could otherwise be
   silently clamped/mapped or poison the next physical tick. Validate all
   current observations, active IDs, pump work and accumulated quantities
   before publishing next-tick load and clock provenance. Ordinary inference
   and age/phase policy unchanged; absence of activity is not a zero-fill
   substitute for a malformed observed active zone. A real late tick fault
   remains subject to existing fail-stop/atomic-tick contracts.
5. **Criticality gain**: finite extreme exponent can overflow before
   clamp; infinite configured gain bounds previously admitted. Validate
   finite parameters and evidence and saturate the bounded target before
   evaluating a separated overflowing exponent. No change to measured
   sigma target, ordinary gain or control topology.
6. **Optional refractory continuation**: require complete chronological
   physical evidence, integral valid zone identities/counters, valid
   event masks and a consistent supra-threshold partition. Duplicate/gapped
   frames, fabricated identities or negative/fractional blocker counts do
   not authorize an extra tick. Does not enable the feature or skip a tick.

## Exact normal-path comparison

Same seed29 small native core on baseline and candidate, 2 ticks/token,
replay capacity3, adaptive plan, four normal reward/presentation/credit
sequences with actual hippocampal store attempted on alternating cases.
Seven independent receipts (initial, plan, post-plan, four sequences) match
SHA bitwise. Final runtime SHA in both arms
`81438b97f536674fc2c650c9710561e3574756a409a9a20d466f959341d0f01d`.
No source/receiver identity claim for G3. Independent Cortex reviewer
confirmed ordinary local semantics, noted receipt geometry and explicit
scope of deferred publication; these are incorporated into the review.

Independent follow-up verifies complete same-geometry tick windows, native
sentinels -2/-1 or actual source IDs, actual single batch (not just a
claimed row count), bounded cell counts, and nonempty source evidence.
Old synthetic frames were corrected to match actual geometry; assertions
unchanged. No extension when the evidence is malformed.

Final targeted root suite: 35 passed and 15 subtests passed (5 old
dwell experiments excluded explicitly). Wider earlier root suite: 96
passed, 6 failures, all six independently reproduced on exact baseline:
four legacy experiment paths reference an archived runner, one legacy
tiny fixture lacks initialized neuromodulatory reference, and one static
AST test expects tick work in the old wrapper rather than _tick_impl.
Only targeted deterministic contracts are included in final CI. Packed
cue/afferent validity read per non-CPU device, preserves valid values;
the FIFO capacity guard also handles a deliberate runtime capacity decrease.
