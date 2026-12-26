# Wave36 — protect scored historical inputs; lossless optional plateau codec

Pinned source `f0ff9fe89febb1da5936dff337390a51f6a32bdb`. Local CPU PyTorch 2.16, OMP/MKL threads 2. No native G3/pilot checkpoint, GPU, external training, or remote publication.

## Verified credit integrity defect

Actual original-source native SLL fixture: two real physical ticks of two×32 Cortex, eventful Mesh, scores computed by normal `predict`, then one input altered before `learn`. The original prediction receipt accepted each independent change, called local teaching, and reported updated=True, loss 0.6911908388137817:

- per-frame zone weight;
- historical owner ring branch activity tensor;
- historical chemistry phasic DA scalar;
- per-frame router_input;
- active zone IDs.

The fixes strengthen the existing process-local prediction receipt, not the mathematical update rule or runtime serialization:

- Frame identity, exact active IDs, zone-weight/route-input and raw fallback winner-mask versions are pinned together with already pinned events/traces.
- Actual used historical Mesh plasticity scalars (DA, NMDA, DA enable and chemistry tick) are pinned. Application-time `modulators` remain the explicitly separate teaching policy.
- Resolve each native active column's exact tick ring slot at scoring. Pin the column identity, trace object identity, all nested receipt/transmission tensor identities and PyTorch version counters, selection tick and latest/current status. On learn, altered, replaced, newly missing or overwritten receipts are detected before consuming the prediction or changing weights. A missing slot at both prediction and learn still follows Wave35's established fail-closed local receiver policy.
- Legacy frame-less compatibility path pins the latest native owner receipt plus its aggregate mesh activity, output gate and IDs. Partial adapters with omitted per-frame IDs use the same fallback IDs as their existing teacher path. Non-native providers without an exact ring resolver do not acquire a new claim of historical correctness.

No tensor data transfer or hash in the version check; process-local structural and PyTorch mutation/version metadata only. In particular this is **not** cryptographic byte authentication against arbitrary .data/native pointer/NumPy writes that bypass version counters; it follows the existing score artifact integrity contract. Exact runtime SHA remains the separate rollback proof. No persisted metadata added by this protection. The unscored standalone learn path remains intentionally available; the stronger proof pertains to scored single-use prediction receipts.

## Experimental compact receipt

Native `DendriticTree.step` generates `on = (self.plateau > 0).float()`. Its plateau data are exactly binary FP32. Keep v1 default; an explicitly enabled column (`column.branch_credit_bool_enabled=True`) may store v2 in the same bounded ring location:

`column._trace_ring[slot][8] = ("branch-credit-v2-bool", tick, act_clone, exact_bool_predicate, sst_clone)`.

The fresh bool predicate comes from the same existing branch computation through an ephemeral local output collector. It has no alias to plateau or the live FP32 cache. No extra conversion/copy on capture, no new current cache field. Native FP32 activity and physical forward remain unchanged. When teaching from v2, reconstruct the original FP32 values (not current act/error dtype). v1 or genuinely current legacy slot retains the original representation; malformed nonbinary v1 plateau or wrong v2 dtype/shape is rejected before mutation. Mixed v1/v2 ring slots restore through the existing full strict and dynamic declared-path snapshot systems. No automatic migration or rewriting of existing v1 records.

Opt-in only because GPU runtime and full snapshot/teaching latency have not been measured. An explicit configuration change is state-bound; also note extra decode work for delayed teaching. This codec is lossless, not a new local learning rule, pruning, or approximation.

### Payload and benchmark

1×1024×7 plateau, actual element sizes: FP32 28,672 bytes, bool 7,168 bytes (4× smaller), potential packed bit representation 896 bytes. With branch activation FP32 and 42-entry FP32 SST vector, actual synthetic receipt tensor payload 57,512→36,008 bytes (37.39% smaller), torch.save of equivalent synthetic tuples 59,425→37,921 bytes. Over 12 active-zone ticks, mask savings 258,048 bytes, approximately 0.246 MiB. Over all retained 16×4 slots, mask savings 1,376,256 bytes (1.3125 MiB). These are receipt payload calculations/serialization measurements, not total machine RAM or GPU VRAM.

Standalone synthetic 1×1024×7 mask codec, seven alternating blocks ×1000 calls, medians:
- FP32 clone 2.766 µs;
- cast-to-bool capture 4.830 µs; bool→FP32 decode 9.103 µs;
- tested uint8 bitpack 49.497 µs capture, 43.951 µs decode.
The implementation takes the already-computed bool predicate from actual step rather than paying the cast capture cost. Full native-sized DendriticTree (P=1024, D=64, K=7) + capture, seven alternating blocks ×80 calls (shared host), medians v1 0.672326 ms, v2 0.683503 ms, heavily overlapping intervals. No measurable speedup established. Bit packing is not installed because decode/encode overhead overwhelms the tested benefit; no GPU claim.

Potential offline alternative at binary true density p: uint32 index list needs about 4pM bytes for M cells excluding metadata; smaller than a one-byte bool mask if p<25%, smaller than bitpack if p<3.125%. int64 halves thresholds. Dynamic nonzero can introduce synchronization and indeterminate allocation pressure; benchmark actual traces, not assume all plateau events are sparse. Do not select codec merely from theoretical storage.

## Tests and exact ordinary parity

17 new cases in two Wave36 regressions: native compact-v1 exact projected state and output including both historical/current teaching, exact full/declared selective mixed restore, invalid plateau values; changed scored frame and owner receipt sources, replaced equal-valued receipt, overwritten slot, legacy latest receipt corruption, and unmodified one-shot learning. Final **53/53** across Wave36, Wave35 historical, Wave34 wiring and Wave28 restore. Earlier related 45 passes + one stale fixture (test_scalable_unified_credit::test_restore_disallows_credit_even_if_clocks_repeat expects pending-credit restore, but prior Wave28 explicitly refuses it). No changes to that old fixture.

Independent pinned original source vs changed default v1 code, actual two native eventful ticks followed by full-vocabulary predict and local learn. No projection/metadata stripping needed, full results identical:
- initial owner SHA `de1d1555ba5ad759c02868796ea60e98d008763a209a781cd1b2a576934f75ae`
- forward owner SHA `6205aebc56e4efa9849b32f29af0d30c82c22015d9116b6aacfbd02705f51d75`
- scores SHA `ae75c7dbf58edc78ac1f878de95996036bc12baa1577dfc31b4c9c288352faeb`
- loss 0.6911908388137817, updated True
- final owner SHA `2a932007fbea08b9dbb138095850e53e7a16b16701c7e6b0b3977de4e4258326`, SLL SHA `fd072cff2f1c84c9eee35ed67096667bd7a0191dd8d3b3815dd7fa83872897d0`

Compact opt-in changes metadata/dtype intentionally; projecting only that flag and losslessly decoding v2 to its equivalent v1 receipt produces exact native full SHA after every tested step and historical/current credit operation. Exact same-instance strict owner restore retains bool dtype and legacy-v1 field. Selective generation snapshots verify their declared state only, not a guarantee of full learning-state restore.

## Research and next proof

- [Wunderlich & Pehle, EventProp (2021)](https://doi.org/10.1038/s41598-021-91786-z) provides exact event-time adjoints for hard-threshold LIF under defined continuous dynamics; gradients can become singular near threshold tangency. Not an immediate proof for discrete Lane1 branch selection.
- [Event-based delay learning (2025)](https://doi.org/10.1038/s41467-025-65394-8) distinguishes emitted and arriving spike event times and accumulates delayed sensitivities at their corresponding event receipts. Reinforces the need for exact physical identity in Lane1's existing local credit, not a new delay rule.
- [SparseProp (NeurIPS 2023)](https://proceedings.nips.cc/paper_files/paper/2023/hash/0b443d358a391166d1fbf551fb53de02-Abstract-Conference.html) demonstrates event-driven computation when sparsity and dynamics allow; Lane1's continuously updated chemistry/mesh/dendrites need their own exact parity and cost proof.
- [Bellec et al., e-prop (2020)](https://doi.org/10.1038/s41467-020-17236-y) motivates separating local eligibility from a later learning signal. Lossless plateau storage preserves the existing local operand; it does not certify the full gradient.
- [PyTorch tensor element_size](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.element_size.html) documents the measured storage element metric.

Next test before default v2: identical twelve-tick native fixture on actual permitted GPU, record proof per receipt of exact FP32 reconstruction, strict physical/state SHA with codec metadata separated, isolated copy and decode time, full snapshot and rollback latency, peak VRAM, and local historical update parity on rare active and empty plateaus. Distinguish typed codec overhead from learned knowledge or language performance. No G3/pilot change without authorized test.

Future work: the stamp pins a historical owner receipt from score to teaching, but cannot prove a frame already came from that owner merely because clocks match when first admitted. That is a larger trajectory-bound provenance problem: commit immutable frame+ring identity at native emission using owner/trajectory ID or source-state digest, validate receipt membership before scoring, preserve exact portable snapshots and bridge rollback. Current exact-owner evaluation transaction and one-use scoring receipt remain in force; no new state schema or simulated causal claim for that further work.
