# Native first-event identity competition: W vs representation replay

**Outcome:** the post-teaching native SLL projector W is sufficient algebraically to reverse the relative role-source contrast in 10/12 matched source pairs. This prioritizes position-specific W-credit localization rather than further freezing the one vector encoder. It is not a closed-loop causal improvement or proof of learned semantic identity.

## What was measured
Two already exposed seeds 302,304; exact previous native acquisition and owner-bank state, and exact post-role-training state and full W hashes from prior pilot. Source pin 4aa429014f4a06ddc96b5140081389e98d477b6b; native source SHA256 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Vocabulary 50,257. All new literal and historical role reads include actual eventfulness, first position, empty prefix. Original role receipts are reused, **not counted as new role inference**. New literal panel runs before and after role training (after owner bank registration) under three histories. Both full native W stages exactly reproduced. Every eligible native diagonal reproduces its exact full 50,257-score SHA (not simply a chosen-column match). Offline cross reads/snapshots do not change native state. All owner and vocabulary hashes match prior state; evaluation rollback passes.

For two opposing roles with short garden path and long quiet garden path, define D_r=(x_short−x_long)^T(W_garden−W_rival). Pairwise reciprocal contrasts are not absolute target margins. Cross r0,W0; r0,W1; r1,W0; r1,W1. Then

    delta D = W-only + read-only + interaction
    W-only = D(r0,W1)-D(r0,W0)
    read-only = D(r1,W0)-D(r0,W0)
    interaction = D(r1,W1)-D(r0,W1)-D(r1,W0)+D(r0,W0)

## Results across two exposed seeds

|Garden/quiet role contrast|302 (6 reciprocal pairs)|304 (6 reciprocal pairs)|Total|
|---|---:|---:|---:|
|Positive native prior|6/6|6/6|12/12|
|Negative with old read and new W|4/6|6/6|10/12|
|Positive with new read and old W|6/6|6/6|12/12|
|Negative actual post|4/6|6/6|10/12|

All eight held-out role comparisons reverse with new W and old reads. Both exact-case cues of seed304 also reverse; both exact-case cues in seed302 do not. In specific held-out passive case seed302 off, D is +0.139 before and −0.905 after. For the six seed304 role pairs, the W-only contribution is −0.302…−0.985, while read-only is −0.023…−0.085. For seed302, W-only −1.015…+0.051; read-only −0.018…+0.015. All 12 role garden/path contrast changes due to W alone are negative (−1.353…−0.627). All 12 actual role garden/path changes also negative. Exact contribution and interactions are in pairs.json and summary.json.

This is strong direction-specific **sufficiency at fixed observed reads**: the changed W can explain the inversion without moving the read vectors. It is not independent causality of a particular training update, and placing an old W in the live organism could modify later spikes and prefixes; no such claim or intervention. Positive reciprocal D does not imply correct absolute output. Short literal onset garden is rank 2 for all six pre-teaching history×seed combinations; after teaching rank2 in three and rank3 in three. All are physically eventful. Long literal onset quiet is rank1 in all 12 stage rows. Its complete result still varies: seed302 2/3→1/3, seed304 0/3→0/3. Short fully correct 0/6 at both stages. Literal reciprocal quiet contrast stays positive in all six pairs but weakens (−0.402…−0.149), and both W and read changes contribute. This distinguishes relative role discrimination from absolute literal onset failure. Restoring W alone is not demonstrated to restore language.

## Audit and boundaries
- 2,220 actual simulation ticks (302 1,132; 304 1,088), 212 SLL updates **including repeated native acquisition and role training**, no extra learning during probes, 24 new literal probes, 104 prior archived role queries referenced (24 first role case rows selected, no new role ticks).
- 36 actual pre/post paired first reads eventful in both stages, 72 full-vocabulary diagonal hash verifications, 72 offline cross scores, 18 reciprocal pairs (12 role and 6 literal). 7 verifier unit tests pass; compact and full scalar pair reports byte-identical.
- Numerical FP32 block closure max error 1.155e−5; actual full-logit native diagonals remain exact. The completed 304 JSON was written before an obsolete console key error. One 302 attempt had strict 1e−5 block closure fail and was repeated with tolerance 1e−4 (see PLAN); discarded attempts not counted in 2,220. A block partition was inherited from prior diagnostics, not five anatomical modules. No claim of full CIs or GPU tests.
- [Archived arm audit](ARCHIVED.md) generalizes the effect across earlier six writer-control arms in these same exposed seeds; 48/48 held-out inversions and 72/72 path contrast deterioration. These repeated measurements are not new independent seeds.
- [Prospective training change](NEXT_HYPOTHESIS.md): instrument native W write effects by onset, continuation, EOS and rival margin from training-only anchors; then a bounded one-sided contrast credit guard with norm-matched control. No restoration of old W or held-out labels at inference. Keep 305–308 sealed until design frozen and pre-GPU gate.

[Reproduction](REPRODUCE.md). Native source, main, public PR63, runtime defaults unchanged. Compact transparent numerical receipts with raw SHA, hashes of retained W and native outputs (no opaque tensors) are included. CPU only.
