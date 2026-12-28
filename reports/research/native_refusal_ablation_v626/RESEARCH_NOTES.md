# V626: shared-B4 causal replay ablation and parameter interventions

Primary sources:
- [Murray & Chiang, Correcting Length Bias in Neural Machine Translation (WMT 2018)](https://aclanthology.org/W18-6322/): short-answer bias in sequence models motivates measuring termination separately from content. V626 never applies a decoding length penalty or changes beam/generation.
- [Geifman & El-Yaniv, SelectiveNet (ICML 2019)](https://proceedings.mlr.press/v97/geifman19a): deliberate selective prediction requires a separate reject-vs-coverage evaluation. Here abstention is a complete native generated "I don't know.", not a threshold or silent EOS.
- [Lopez-Paz & Ranzato, Gradient Episodic Memory for Continual Learning (NeurIPS 2017)](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html): measuring sequence and transfer between training tasks motivates order/exposure and preservation controls.

Preregistered two seeds 6091/6093; base 26 and wide 52 actual old training trace rows, same previous source/heldout prompts and waterfill V625 algorithm (no heldout labels, no global B fit, no production changes). All branches operate on one B4 snapshot per seed/span, never four independently acquired B states. B hippocampus-only native recording, then four real B replay waves with same original source column norms. Branch conditions, all single actual native train waves:
1. AB_only: 12 interleaved old/new lessons, no refusal.
2. U_only: 10 supervised refusal lessons, no AB.
3. AB_then_U: original 22 lessons in V625 order, mixed control.
4. U_then_AB: same 22 lessons and inventory, reversed block order.
5. AB_then_U_frozen_EOS: same 22 visits/order, only EOS writes withheld. In CONTINUE still performs native content credit; in STOP native teacher credit exists but EOS write is zero. No forced EOS, no external reject output or inference gating.

AB-only and U-only have different doses on purpose; direct comparisons isolate adding a block but do not claim matched total lesson exposure or equal physical ticks. The order and frozen-EOS controls are matched by exact teacher inventory and visit counts, not guaranteed identical actual physical ticks or effective scored events. Per-branch directional norm cap stays anchored to the original post-hippocampus W, not reset/increased by branch. Full original protected score drift checked across B4 and branch, exact unchanged source memory and untouched columns. All results A/B/U fully native generation, heldout variant input sets. Empty EOS with events is a failure, never learned refusal.

Three reversible parameter counterfactuals on the actual mixed branch: final physiology/W except exact B4 EOS column; final physiology with the entire exact B4 W; B4 physiology/W except exact mixed EOS column. These are isolated diagnostic weight substitutions using actually acquired parameters, not a decoder correction, no future automatic application; verify non-W state unchanged at intervention and exact return of owner/W after evaluation. Neither candidate is installed. Necessity/sufficiency are conditional on that specific paired checkpoint and raw first-event score/trajectory, not all contexts or production. A/B/U results distinguish eventful EOS, silence, incorrect content, exact refusal. Per-event scores and physical ticks retained.
