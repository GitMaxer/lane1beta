# CAM XCIII — source-conditioned paired first-content + EOS readout correction

## Motivation and scientific boundary

XCII proved actual source delivery to native Pool C (known 2→12/12) and a theta opportunity, but 270/270 first native decisions were immediate EOS. Additional read-only audit of the exact archived XCII raw SHA 62d6f931374aeda56e9212736c4f2060a4f77e872be316c8cc7374fb3d367bc1 splits first-token margins: after hypothetical **offline arithmetic** exclusion of EOS, desired content is top1 only 2/12 (ordinary admitted-bucket retrieval 3/12), both-correct content pairs0/6, target-minus-strongest-other-content mean−0.45740, paired orientation contrast mean−0.02609. Thus EOS-only change cannot establish context-sensitive content. [Exact XCII offline ceiling rows](cam_phase93_xcii_first_content_ceiling_2026-12-28.json).

Relevant ideas from [online passive-aggressive multiclass margins](https://www.jmlr.org/papers/v7/crammer06a.html), [orthogonal gradient descent](https://arxiv.org/abs/1910.07104), [gradient projection memory](https://arxiv.org/abs/2103.09762), and [context-faithfulness under knowledge conflict](https://aclanthology.org/2023.findings-emnlp.968/). We adapt local geometry, not an external LLM, end-to-end optimizer, or those full algorithms.

**Scope:** experimental explicit W-only training correction from actually observed native features, no new inference/runtime hook, no forced token, no theta bypass, no fabricated physical learn_batch update. The complete native acquisition is ordinary preexisting training. Each correction is one explicit atomic local projector write with no elapsed physical ticks and no increase in native update counter. Whole-ecosystem integration requires later review; main independently received validated I–XCI narrow components at a352312. Research started from exact XCII 52a34bf8f6aa957f3d628f1824647e0e2d4d95b3, not from main. [Issue #43 independent selective integration](https://github.com/GitMaxer/lane1beta/issues/43#issuecomment-8151942515).

## Actual source-bound study

Four factual keys × four source presentations acquired through 16 real native terminal stores (actual valid/acquired clocks); each key has two distinct values in adjacent intervals and two contradictory independent values in the third interval. Two source keys belong to correction-fit, two other acquired keys held out entirely from correction (not held out from native knowledge acquisition). Content label pairs shared across train/held, opposite-validity orientation counterbalanced. Test worlds use identical held-out prompt text per key, no desired value in prompt, valid/known scope only limits native eligible source addresses; no external answer lookup in decoder.

Use same fixed four real repeated query presentations as XCII event-bearing arm, no artificial phase reset. Observe actual full-vocabulary native decoder event and decoder_input(last_features); hash exact row, logits, query, physical frame IDs, eligible source receipt and actual episodic norm. Capture only complete correction-train A/B pairs with two valid source-positive eventful first decisions and nonzero actual input-memory norm. Never borrow held rows, infer source IDs or substitute a reference into free generation. Fit separately captured *teacher-conditioned* actual terminal rows for train-owned legal target prefix, before any correction; source-authorized actual prefix is used only in the terminal diagnostic. Capture native first free response and terminal reference trace independently. Holdout free and terminal evaluation occur after correction selection, never enter fit.

No complete paired source or no eventful terminal witness => explicit nonadmission, ordinary baseline only for that seed; report every preregistered seed including failure of admission. Never select a replacement seed or modify eligibility to force admission. Degenerate protected direction also nonadmission. Probe first attempt on seed1009 hit the missing pair guard; revised reporting preserves that exact seed and no writes instead of discarding it. Fresh seed list locked before observation: 1009/1013/1019. Pilot 997 separate.

## Mathematical proposal and controls

Let x_i be the actual native first-event read vector, z_i=x_i W its actual full-vocabulary logits, t_i canonical content, e EOS, r_i strongest other non-EOS and non-target token (argmax decided from actual training logits). For observed complete pair A/B with different labels a,b define c=(z_A[a]−z_A[b])−(z_B[a]−z_B[b]). The local error-like direction for each negative n∈{EOS,r_i} is

d_(i,n) = σ(m−(z_i[t_i]−z_i[n]))(e_(t_i)−e_n), m=0.15.

The common first-token direction C = Σ x_i⊗(d_i,EOS+d_i,r). The pair contrast term H = Σ σ(m−c) (x_A−x_B)⊗(e_a−e_b). Only real fit features and declared training labels determine these terms. No backpropagation through native encoders, no injection into Mesh logits. Protect the span of actually observed train-owned terminal features T via SVD Q and P=I−QQᵀ; in real arithmetic T(PD)=0 (measured after FP32 rounding, no global retention claim).

Directions compared at equal realized Frobenius endpoint radius 2 (fixed from earlier CAM bounded readout studies; no fresh tuning):
- ordinary native acquisition, no extra W write;
- CE control P Xᵀ(y−softmax(z));
- onset/EOS-only control P Σ x_i⊗d_i,EOS;
- source_pair normalize(PC)+normalize(PH);
- shuffled_pair normalize(PC)−normalize(PH), inverted within-pair source assignment (same common credit and matched norm, not a random new label or heldout-tuned control).
Normalize final nonzero direction to radius2; exact rounded actual norm error ≤1e−5, terminal logit drift ≤1e−5. All four candidates preflight before writing; no special arm admitted independently. All share a common acquired W and same train feature bank/hash, exact owner rollback per arm. Full conditional/native free eval uses actual complete native state. CE control here is a **projected normalized atomic local correction**, not another round of native batch training, and ordinary is no correction.

## Pilot: seed997 (exploratory, excluded from fresh counts)

16 actual stores, 96 native acquisition ticks. Only one of two train pairs met both-source eventful criteria (2 first rows,2 actual terminal protected rows). Ordinary/CE/EOS/source_pair/inverted-source train free exact+EOS 0/1/1/2/0 of4; source_pair trained pair both correct1/2, other arms0. Held free exact+EOS 0/1/1/1/0 of4; both correct0/2 all. Source-pair held content-pair signs 1/2 vs0/2 other controls; pilot cannot establish transfer. All four held conditional EOS events correct in each arm, protection applies exactly to recorded fit terminal features only. [Pilot raw](cam_phase93_source_credit_pilot_2026-12-28.json.gz) and [independent audit](cam_phase93_source_credit_pilot_audit_2026-12-28.json).

## Fresh locked results

The three fresh locked sources comprise 48 actual terminal records, 288 physical acquisition ticks. Captured 12 correction-fit free/conditional cases before any candidate, evaluated 176 separate actual free cases (160 on admitted seeds with all 5 modes, 16 ordinary-only nonadmitted), 2172 actual measured warm/prompt/free and independent conditional ticks total (168 fit +2004 evaluation; same physical tick IDs can recur after exact rollback, these are actual executions, not a single continuous trajectory).

- Seed1009: **nonadmitted** (no complete native source-bound first pair; ordinary baseline first eventful0/8 known, free0/8). No alternative seed chosen and no candidate W write.
- Seed1013: admitted with 4 first /4 terminal fit rows; seed1019: admitted with 2 first /2 terminal fit rows. Actual first decisions eventful in all 160 evaluation rows from these two seeds; scoped known positive 7/8 train and 8/8 held per arm, nonknown positive0/8 train and held per arm. All four corrected modes same actual norm2 up to 7.3e−9; actual recorded terminal max logit drift ≤1.84e−8, no nonprojector mutation. Their real teacher-terminal EOS correct8/8 for each split/arm.
- Below, compare paired admitted cohort (two seeds), not ordinary pooled across failed admission. Held keys acquired by native wave but never in correction or margin optimization.

| Arm / split | Free exact+EOS /8 | Both free /4 | Best content (offline) /8 | Both target signs /4 | Mean pair contrast | Mean target−EOS | Mean target−strongest other | Conditional terminal correct /8 | Nonknown nonempty /8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary/train | 0 | 0 | 1 | 0 | -0.1114 | -2.6511 | -0.5248 | 8 | 0 |
| ordinary/held | 0 | 0 | 1 | 1 | -0.0282 | -2.5509 | -0.4663 | 8 | 0 |
| ce/train | 3 | 1 | 3 | 2 | 0.2033 | -0.6491 | -0.5564 | 8 | 4 |
| ce/held | 0 | 0 | 3 | 2 | 0.2281 | -0.9271 | -0.5639 | 8 | 4 |
| eos/train | 2 | 0 | 2 | 0 | 0.0833 | -0.4266 | -0.5806 | 8 | 6 |
| eos/held | 0 | 0 | 3 | 2 | 0.1304 | -0.7116 | -0.5577 | 8 | 4 |
| source_pair/train | 0 | 0 | 4 | 3 | 0.8636 | -1.2112 | -0.1547 | 8 | 0 |
| source_pair/held | 0 | 0 | 4 | 3 | 0.7617 | -1.3680 | -0.1264 | 8 | 0 |
| shuffled_pair/train | 0 | 0 | 0 | 0 | -0.8002 | -1.1129 | -0.8285 | 8 | 2 |
| shuffled_pair/held | 0 | 0 | 0 | 0 | -0.5928 | -1.2837 | -0.7265 | 8 | 0 |

Pairwise target signs means A's correct content logit > B's and B's correct content > A's, not that these beat every competing token. Best content ignores EOS **offline only**. Source-conditioned pair direction improves held pair orientation: mean +0.7617 (CE +0.2281; reverse −0.5928) and both correct target signs3/4 vs CE2/4, flipped0/4. Correct best non-EOS held4/8 vs CE3/8, ordinary1/8; real held exact+EOS remains0/8 all. CE produces3/8 actual train free completions including1/4 pair; EOS2/8, pair direction0/8 despite improved content geometry. Source_pair all eventful immediate EOS in both splits; nonknown empty is not genuine learned abstention. CE/EOS generated nonempty nonknown responses despite no eligible positive evidence. Thus avoid automatic deployment. Pilot success did not replicate as free correctness.

[Fresh raw rows](cam_phase93_source_credit_fresh_2026-12-28.json.gz) SHA256 244b49b6fa225525aec7663b000d4b23e8b960826a82b51623ebd8a3efc18e05; [independent audit](cam_phase93_source_credit_audit_2026-12-28.json), all hashes verified, source package 4a46029dcb7a06d84966fa17b25871877dfb6af25eb39437c9fb3737f3a2be44.

### New offline fit-only feasibility gate

With P exact terminal-nullspace projection, each target-vs-rival margin requires radius at least max(0,m−gap)/(sqrt(2) ||P x_i||). For paired targets, required orientation bound max(0,2m−c)/(sqrt(2)||P(x_A−x_B)||). Necessary lower bound for 1013 is 2.10834 > 2, for 1019 1.43267; lower bound alone not sufficiency. To disambiguate heuristic failure from genuinely infeasible protected update, derive fixed-budget full-vocabulary max-min margin primal/dual: max over ||D||_F≤R of min_j (g_j+<A_j,D>), with A_j=P x_i⊗(e_t−e_j). For any simplex λ, dual upper bound U=Σ λ_j g_j+R||Σ λ_j A_j||_F. The explicit rounded candidate direction from a dual search supplies lower margin L. SciPy SLSQP searches only actual train rows' low-rank span, independent full-space bound and actual rounded matrix arithmetic verified; no runtime installation, no heldout features, no claim of deployed improvement. [Certificate](cam_phase93_source_credit_feasibility_2026-12-28.json).

| Seed | Original min margin | Dual upper | Rounded primal lower | Gap | Conclusion under exact protected norm≤2 |
|---|---:|---:|---:|---:|---|
| 1013 | −3.14404 | −0.4777900 | −0.4777927 | 0.00000266 | No all-positive training margins; not solvable by rotating update within exact terminal nullspace at this radius. |
| 1019 | −2.32237 | +0.4232587 | +0.4232355 | 0.00002316 | Fit-only feasible corrected margins, heuristic source_pair left EOS winning; a better joint solve is worth independent qualification. |
| 1009 | — | — | — | — | No real complete source pair; no correction / certificate. |

Bounds are numerical certificates for the exact projected fixed fit feature model; not guarantees under arbitrary changes in representations or tolerated leakage. The rounded witness norm<2, terminal max drift≤1.12e−8. The dual solution was never applied to live W. Future first-content training can choose a prespecified margin objective and fail closed at insufficient budget, rather than increase an unbounded update.


## Decision for future implementation

**Research direction advanced, no default promotion.** The matched-norm source-conditioned component improves actual relative content geometry on this small independent correction-held cohort beyond an inverted orientation control, while CE/EOS moves closer to onset; neither proves generalized opposite-world free answer. Do not select solely on local margins or relax EOS protection by stealth. Next, implement a bounded, receipt-bound max-min joint onset/content solver with primal/dual proof of feasible vs infeasible update and a fixed terminal protection/budget policy. Test it on fresh source pairs with CE, source_pair and matched blind controls, retaining nonadmission and real free/terminal endpoints. For the infeasible branch, analyze legitimate source-conditioned encoder separation or a separately qualified resource budget, not forcing EOS or exceeding cap. Rerun against current main only on a separate integration copy after review.

## Validation and reproduction

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_source_pair_credit_probe --seeds 1009 1013 1019 --out /tmp/xc93.json

python -m tools.probes.cam_source_pair_credit_audit /tmp/xc93.json --out /tmp/xc93-audit.json

Independent evaluator verifies actual raw feature/logit hashes and xW, strictly training-only key selection, eligible source IDs, query/physical token-clock receipts, actual no-update on nonadmission, FP32 W delta, offline NumPy reconstruction of projected directions (including reversed pair control), norm and terminal drift. Free exact+EOS, target-vs-EOS and target-vs-other-content margins, opposite pair signs, orientation contrast and teacher conditional terminal correctness reported separately.

Full existing branch CPU workflow selection plus CAM tests: **3427 passed, 8 skipped, 15 subtests** (438.10 s); separate NightLab glob selection **1006 passed** (92.37 s). Focused final test with actual archived fresh data and held-key contamination mutation independently passed (1 test, not additive); Python compilation passed. The full CPU selection used the initial pure version of the same unit test; final archive assertions verified separately. Optional offline feasibility tool executed successfully with local SciPy 1.17.0; it is not an active runtime dependency. Exact runtime package hash checked against raw probes. No merge or main change. New GitHub CI requested by publication.

G3_tested=false; release_permitted=false.
