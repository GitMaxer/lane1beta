# Orange-05 — full-vocabulary local margin plasticity in the real organism

Research-only candidate, parent Orange-04 `b237e2a5e6023be5c91ab2186c86d5ef456938b3`. No native runtime/default or shared/main changes. Orange-04 established that genuine acquired CA3 source cues causally change the physical mesh and full-vocabulary scores, but did not change any winning token in eight fixed-owner comparisons. This phase tests whether the resulting actual physical features can learn useful output competition with a bounded local update, rather than introducing a detached decoder or masking EOS.

## Mechanism and mathematical constraint

Let the native pending physical SLL feature be $x$, $u=x/\|x\|$, and current full vocabulary logits $s=x^T W$. For the actual native teacher target $y$, define $b_j=[(m-s_y+s_j)/\|x\|]_+$ for all competitors $j\ne y$, with $m=.10$. For the minimum norm rank-one update $\Delta W=u h^T$ that satisfies the requested margin, use

$$h_y=z,\qquad h_j=-[b_j-z]_+,\qquad z=\sum_j[b_j-z]_+.$$

A descending sort and cumulative sums identify the exact active rival set; no top-k competitor cutoff, alternate vocabulary, or teacher outside the original actual native pending credit. Scale $h$ by $\min(1,B/\|h\|)$, where $B=\eta\|x\|\|e\|$ is the native SGD rank-one norm budget for that actual event. When this scaling is active, the requested margin need not be attainable. Stock uses its original update. This is a matched **upper** norm budget, not equal realized weight movement; neither equal FLOPs, wall-clock speed nor energy saving is claimed.

The guarded variant adds a second scalar $\alpha\in[0,1]$ to retain previously positive full-vocabulary margins on captured actual teacher feature rows $x_i$ (not active query physiological states), to floor $\min(g_i,.05)$. For every old rival $j$, the change in its target/rival margin is affine in $\alpha(x_i^T u)(h_{y_i}-h_j)$. Use the most restrictive adverse slope among all current positive prior rows and every rival, then verify the rounded FP32 native W; reject an update if its budget or prior-positive certificate fails. Already wrongly classified rows are not counted as protected learned knowledge. No held-out row enters protection, no fallback response, no changed inference procedure. Hook is local to the actual teacher wave; no production installation.

Motivation (not a reproduction of these algorithms): [Passive-Aggressive algorithms](https://www.jmlr.org/papers/v7/crammer06a.html), [MIRA ultraconservative multiclass updates](https://www.jmlr.org/papers/v3/crammer03a.html), [Gradient Episodic Memory](https://papers.nips.cc/paper_files/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html). Lane 1 V625/V675 motivate exact full-vocabulary competition and no forgetting claims from algebra alone.

## Matched prospective actual native protocol

Fresh CPU Flat 2×128 Coincidence owners seeds 7501/7503, GPT-2 BPE vocabulary 50,257. Two witnessed old source roles A/B, then two new roles C/D; four exposures each to A/B and three each to C/D (14 actual teacher lessons/arm). Same initial owner and source inventory within each seed; same native physics, actual teacher schedule, dendritic learning, native context address, three ticks per token, native local projector SGD, representation/mesh weight updates held frozen in every arm. Original stock vs waterfill vs guarded waterfill. The input genuinely contains both participants in this fixture; therefore held wrappers test known observed contextual bindings, not missing-partner deduction or a general language parser. Test original plus alternate alias/wrapper for each trained role, absent-source U, no answer injection. Strict free success: exact full text, learned EOS and eventful token steps. Re-load exact training owner before each evaluation group and restore afterwards. All training and history receipts are source- and actual physical tick-bound; complete arrays in raw JSON, receipt verifier separately checks them.

## Verified actual results

| Seed | Arm | Actual scored spiking / dendritic | Positive teacher margins after update | Previously positive margin losses | Old before (/4) | Old after (/4) | All after (/8) | Applied norm sum | Sparse column writes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7501 | stock | 41/42 | 25/41 | 22 | 0/4 | 0/4 | 0/8 | 15.059 | not measured |
| 7501 | waterfill | 36/42 | 36/36 | 35 | 2/4 | 0/4 | 2/8 | 2.449 | 336 |
| 7501 | guarded_waterfill | 38/42 | 13/38 | 0 | 0/4 | 0/4 | 0/8 | 0.913 | 532 |
| 7503 | stock | 35/42 | 21/35 | 15 | 0/4 | 0/4 | 0/8 | 12.685 | not measured |
| 7503 | waterfill | 36/42 | 36/36 | 50 | 2/4 | 0/4 | 0/8 | 2.583 | 328 |
| 7503 | guarded_waterfill | 37/42 | 13/37 | 0 | 0/4 | 0/4 | 0/8 | 1.042 | 457 |

Total: 84 actual lessons, 924 training ticks, 223 native scored spiking events, 252 dendritic updates; 84 free evaluations (72 known, 12 unknown), 897 actual free ticks. Complete direct root restore on both seeds; equal source schedule and actual vocabulary. All 72/72 known query onsets had a unique actual scoped CA3 cue; 72/72 were eventful; 66 nonetheless failed the strict free answer test.

## Interpretation and release gate

- Stock produced only immediate learned EOS for known queries in both independent owners. Waterfill improved immediate teacher competition to 72/72 post-positive actual scored events across both owners and lifted old-role free behavior from 0/8 to 4/8 across two seeds, specifically the same Miv role and its alternate wrapper. It did **not** solve both old roles.
- After new C/D lessons both seeds lost all old free successes (0/8 combined old test cases). One seed produced 2/8 correct new/old free test cases (Koa and wrapper), the other 0/8. Thus old free forgetting replicated, but learning of the new role did not replicate. No generalized transfer or reliable retention claim.
- Guarded waterfill caused zero losses of previously positive fixed teacher margins on both owners (unprotected stock 37, waterfill 85), while strict free behavior remained 0/8 before and 0/16 after. Algebraic retention is real on the captured fixed features but cannot establish biological recall. Current physical query state and role-conditioned onset/completion must be tested separately.
- Measured sparse column writes 664 (waterfill) and 989 (guarded); stock dense work was not instrumented for changed-column counting. Norm sums much smaller than stock under the same per-event upper budget, not equivalent physical update effort. No variant is release-qualified.

The primary failure mode is not merely source lookup: actual first source cue and physical event existence do not imply correct output. Guard protects frozen teacher feature classification, not the current drifting organism's query response. Unknown source denies CA3 cue, but this is not a learned refusal. Do not activate any variant by default or merge as a production readout. Dense full-vocabulary verification has memory/time overhead; sparse column counts are logical measured local writes, not system speed. This is a tiny two-seed CPU experiment, no G3, GPU or energy claim. Next: stable identity anchor + fact-specific trace slot, input-only context residual at actual Mesh, matched angle sham, genuine prefix, then source-conditioned remeasurement/current physical retention rather than protection of stale teacher rows.

## Reproduction

`native_margin_learning_probe.py --assets PATH_TO_GPT2 --seed 7501 --out MARGIN_7501.json` (repeat seed 7503). Use the same pinned native source, CPU Torch and local experiment paths as Orange-04. GPT-2 assets are unchanged original vocab.json/merges.txt; SHA-256 verified by the BPECodec fixture. Verifier: `python verify_margin_learning.py MARGIN_7501.json MARGIN_7503.json` or `run_margin_checks.sh` (checks source pins including `NATIVE_CYCLE_PINS.sha256`; optional assets/output arguments execute both fresh runs). Five new local math unit tests plus 24 selected prior context/BPE/apical tests: `CYCLE_TESTS.txt`. Raw report includes physical frames, source/owner receipts, actual teacher feature and native update certificates; not a claim that data-only verification reproduces the owner physics.
