# CAM LIII: packed ternary temporal Mesh credit with residual feedback
**Experimental transport; default off.**

In the native SLL local learning path, the existing eligibility filter yields actual time-resolved Mesh population credit. Only that Mesh learner input is quantized: the actual full-precision router, apical, temporal-vector encoder and projector credit paths are not replaced. Every eligibility tensor and DA/NMDA sample belongs to the exact same actual physical tick. No extra physical event, no eligibility from other times, no BPTT. Baseline observes the actual native dense transport and computes a comparison carrier; stateless and residual-feedback treatments actually encode, then decode a packed two-bit ternary wire before invoking the unchanged native Mesh learner.

For each completed observed dwell, scale S=max absolute credit entry; encode q_t=S*sign(x_t+r_{t-1}) when abs(x_t+r_{t-1})≥S/2, else 0; r_t=x_t+r_{t-1}-q_t. Residual resets per dwell, and physically absent/all-zero rows stay exactly zero, retaining residual without emission. The signed componentwise cumulative error is bounded by S/2 for feedback under the finite source geometry. This is a **lossy** local credit representation, not a proof of exact weighted synapse updates. Per-tick eligibility differs, so actual write effects are independently reconstructed and measured. Payload is truly encoded as 2 bits/entry (code 3 and nonzero padding rejected) plus one float32 scale per dwell; shape/tick metadata held separately. Decode currently materializes dense credit for the native learner; payload-size result is not global memory, networking, end-to-end speed or energy evidence.

## Actual evidence
Three fresh seeds 233/239/241; 1032 matched physical new-training ticks (344 per arm), 88 actual local Mesh writer calls and 226 actual credit source ticks per arm (264 calls, 678 credit ticks across all treatments). Independent audit reconstructs exact native weighted proposals with structural non-pruning row checks and normalization, and proves native actual post-write digest equals the independently computed proposal. Separate wire audit independently verifies ternary bits, source/used credit, eventless rows and cumulative error.

| Aggregate per arm | Dense native | Stateless ternary | Feedback ternary |
|---|---:|---:|---:|
| Actual dense credit payload bytes |115,712|115,712|115,712|
| Measured encoded carrier bytes |7,584 (comparison only)|7,584|7,584|
| Used nonzero values |16,640|3,056|3,972|
| Max cumulative component error / scale |0|1.484480|0.499955|
| Sum dense-v-used post-write W Frobenius drift |0|.02069868|.01608423|

Actual encoded carrier is **15.26× smaller (93.45% reduction)** at this narrow interface, excluding separately held shape/tick metadata. Feedback lowers the accumulated dense-v-used native W drift by **22.29%** versus stateless, though not to zero. All three arms have identical aggregate native language counts on this small fixture: old conditional28/72, new23/51, fresh28/66; free old/new/fresh each1 correct; zero both-correct pairs. This is a useful payload and residual-control result, not a claim of full language quality parity or generalized learning. No G3 or accelerator result.

Source SHA 1b7043a79f409e4cd3ab389b661a6a40fe533d51f9f46039e3d3c276b2962991; [raw gzip JSON](cam_phase53_native_ternary_mesh_credit_2026-12-28.json.gz) SHA 6b14472d8b46b2612409850bdc58a0c45c43ff2a5a0b012fc7a0dc4985cbbdf0; [audit](cam_phase53_native_ternary_mesh_credit_audit_2026-12-28.json) SHA 8f4319a1939184fbfe147a3eed2bb94f9fae794b7cacc50b36b9490d288c8e9f. Unit 8 passed (including malformed frames, exact cumulative bound and zero rows).

## Research
- [ICLR 2026 Difference Predictive Coding for Training SNNs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aa31dc84098add7dd2ffdd20646f2043-Abstract-Conference.html): sparse ternary communication inspiration. This implementation changes only actual Mesh credit transport, not the paper's network/loss architecture.
- [Traces propagation: forward-only SNN learning](https://iopscience.iop.org/article/10.1088/2634-4386/ae2ef9/meta), [BrainTrace linear-memory online learning](https://www.nature.com/articles/s41467-026-68453-w), [local temporal learning](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014545) motivate preserving actual temporal/local source eligibility.

G3_tested=false; release_permitted=false.

Local CPU contract: 3349 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
