# Wave34 — external decoder numerics and role invariance

Base: 9ff448f4eee4896405f69820fe9e8d636948f756. CPU-only; no changes to native neural, physiology, memory, or generation code. No G3, GPU, checkpoints, in-flight trainer experiments or release decisions. Native runtime identity is not inferred from external training tests.

## Verified numerical defect

For finite FP32 equal logits z=(1e20,1e20,1e20), x=[1], target column 1, chunk=2, the pre-patch exact_chunked_loss returned 0 instead of log(3), gradient W=[1,0,1] instead of [1/3,-2/3,1/3], and gradient x=2e20. Both score_full_vocab and raw_scaled_metrics gave mean NLL=0. The issue is loss of the shifted log partition when it is added to a large common offset. Recovered probabilities then become 1 for every equal column.

Use per-row maximum m and centered log partition l=log sum_j exp(z_j-m). On merging a block B with maximum b and centered log partition l_B,

m' = max(m,b),
l' = logaddexp(l + m - m', l_B + b - m').

Store m and l separately through forward/backward. With target masses a_j (including mixed hard/conditional-soft targets),

L = -sum_j a_j [(z_j-m)-l],
dL/dz_j = (sum_k a_k) exp((z_j-m)-l) - a_j.

The FP32 training contract and full vocabulary normalization remain unchanged; finite logit blocks with unrepresentable FP32 CE fail closed. Zero-mass support is excluded before multiplication. This is stable in the reproduced case; FP32 GEMM and gradient accumulation can still lose information at extreme magnitudes, and the exact nullspace of common offsets is not a floating-point equality claim. Scoring preserves FP64 when supplied, avoiding false ties for separately representable FP64 columns. Raw/scaled metrics retain their eventful/silent denominator, earliest-column tie-breaking and byte budget; numerically extreme norm reductions re-scale only fallback rows/columns. A zero norm factor times a very large finite norm now gives the correct uniform floor, rather than forming an intermediate infinity before multiplication by zero.

Primary reference: Milakov and Gimelshein, Online normalizer calculation for softmax (2018), https://arxiv.org/abs/1805.02867 . This implementation is an ordinary chunked PyTorch reference, not a fused kernel; no speedup is claimed.

## Verified external fit boundary

Heldout token IDs now undergo the same explicit vocabulary-domain check as training; otherwise tensor indexing with -1 selects the last column. The external fit previously checked source projector and token mapping only before heldout evaluation, and numerical torch.equal misses signed-zero changes. Checks now compare exact projector bytes, shape/dtype/device, and token mapping both before and after the heldout loop. A tiny external-model fixture exercises actual fit orchestration; injected heldout signed-zero or mapping changes are rejected. This is a boundary check on the projector/map only, not a full native transaction, and no restoration is attempted for a misbehaving caller. The receiver-state identity field remains caller supplied.

## Role/filler geometry: nuisance-invariant contrast

The new standalone role_nuisance_margin probe extends Wave33 family-hull diagnosis. Aim at an *independently adjudicated*, fixed two-target semantic contrast, and a nuisance known to preserve the intended target (e.g. equivalent paraphrase). Do not require invariance to semantic filler substitution when the correct answer actually changes. Given fixed observed post-axis decoder features x_i and train-only equivalent-form pairs, stack N=[(x_i-x_j)^T]. An ideal difference of two output columns d with ||d||<=2R preserves the chosen nuisance iff Nd=0. Let Q be an orthonormal basis of ker(N); then d=Qu, ||u||<=2R, and the restricted maximum common signed margin is

max_{||u||<=2R} min_i s_i x_i^T Q u
  = 2R dist(0,conv{s_i Q^T x_i}).

Estimate the numerical nullspace by SVD, report singular spectra and the configured rank threshold, and apply the existing convex-hull witness solver to projected training observations only. Materialize the approximate direction in original coordinates and score all training and independent family-disjoint heldout rows. The reported nuisance residual in original coordinates must be small; only independent semantic adjudication establishes that pairs truly preserve the target. Near-zero projection stays inconclusive rather than being promoted to a formal rank certificate. No full-vocabulary or actual materialization feasibility is implied.

Synthetic controls:
- Equivalence changes e2 while role target follows e1; nuisance-nullspace dimension 1, zero nuisance response, 2/2 heldout margin passes at required margin 1. Changing heldout features does not change fitted direction.
- Target signal entirely in e2, also the purported nuisance: unrestricted fit passes 4/4 training positions but invariant projection has no usable direction (0/4). This motivates checking whether the invariance claim or representation must change, rather than training a stronger decoder blindly.

Future native evaluation: same seeded, restored organism; actual eventful traces with source/time/trajectory and answer-choice receipts; family-disjoint capture; predefined equivalent-form transformations; report coverage/abstentions, rank threshold sensitivity, native readout bounds, ordinary actual free rollouts and recovery. No causal claim follows from observational equivalent-form pairs alone. For actual causal interventions, the rationale is distinct: Geiger et al., Causal Abstractions of Neural Networks (NeurIPS 2021), https://papers.neurips.cc/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html . Their interchange-intervention protocol informs a subsequent explicit native causal validation; it does not license unverified splicing of live state.

## Test evidence

Initial CPU existing/new objective and geometry tests: 35/35. Expanded Wave15 training math plus fit and norm controls: 73/73; subsequent targeted metrics 13/13; standalone new tests including nuisance diagnostic: 16/16 before final source-byte and uniform-floor additions. Final complete focused suite: 78/78 CPU tests passed in 29.43 seconds (test_wave34_language_math, test_sll_bulk_objective, test_trace_role_geometry, test_wave15_training_math). Native free-generation behavior, transfer/retention, throughput and GPU precision/performance not tested.

## Follow-up P0: late native generation rollback telemetry

The root's actual small native CPU generation probe reached an injected decoder failure once, but full exported-state SHA differed after rollback: five live synapse groups altered both last/cumulative useful NNZ fields (ten scalar tensors) and three newly materialized zonal-mask attributes persisted. This was not an inference error before the decoder or an abstract fixture only. Selective Cortex beam snapshots omitted `last_useful_nnz` and `cumulative_useful_nnz` although existing MAC counters were already trajectory-owned. The SLL snapshot omitted `last_zonal_source_mask_any`, `last_zonal_source_mask_count`, `last_final_mesh_zonal_source_mask_any`. Existing missing-path sentinels now preserve both absence and values; no default initialization, new mask logic, counter reset, checkpoint reload or weakened state hash. Successful committed trajectory telemetry remains real.

One actual same-instance CPU regression passes: two injected late failures with initially absent mask fields, a successful normal committed generation, two more injected late failures with existing masks (deliberately distinct preexisting count). Each failure must reach the native decoder, alter live counter state during the call, restore all before-image counters/mask values or absence and match the full exported SHA exactly. Normal commit advances counters and changes SHA. The manually assembled fixture explicitly initializes its already-required neuromodulation reference; the production constructor is unchanged. 1/1 passed in 16.92 seconds. Actual full G3 rollback and GPU still untested.
