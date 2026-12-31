# Y22: four-context native sequential acquisition and retention

**Research result: positive across both prospective seeds, not release admission.** Exact shared Wave 4 base `e6b2d20` and prior Yellow Y21 `833f0bf`. No shared/main runtime file, default policy, optimizer, native SLL implementation, tokenizer or inference output mask changed. Only isolated experimental runners and evidence in Yellow.

## Experiment

Two independent seeds (3233, 3251), four matched fresh Flat 4×256 CPU owners per seed. The five actual one-GPT2-BPE identities Mia, Ada, Eve, Ivy, Leo each have four different relation partners across north/east/south/west archive contexts. Offset +1, −1, +2, −2 modulo 5; no correct answer literal or answer token in the query. Two independently annotated literal fact sources per slot (40 facts, 20 functional slots), 40 training query variants and 20 never-trained held wrappers. Source and teacher inventories are separate: actual cue/context/operation select the row and fixed axis, not target or partner label. Source annotation is supplied, not autonomous semantic parsing or externally authenticated truth.

Each live owner is taught phase A (north/east) in 3 waves ×20 lessons at 600 physical ticks, evaluated on all 20 held queries, then taught phase B (south/west) only in 3 waves ×20 lessons at another 600 ticks. No A lessons, replay, old-feature bank or held examples supplied to B. Original Y08 STOP positive-floor guard is reset at the phase boundary uniformly, within its original 24-source cap. Same original native trainer, full 50,257-token free generation, identical per-arm training schedule and physical budgets, learned EOS required. All pristine held 160/160 eventful and wrong, no rejected/discarded owner.

Q4 uses the Y21 quaternion sign permutations on each contiguous four-coordinate block, preserving the original 64D stable identity-role anchor and event rows. The model receives the actual transformed native CA3 query: `R0=(a,b,c,d)`, `R1=(-b,a,-d,c)`, `R2=(-c,d,a,-b)`, `R3=(-d,-c,b,a)`. For the same anchor, the four actions are mutually orthogonal and norm-preserving. There are no learned geometry parameters or extra vector dimensions. Explicit bounded current literal context binds the axis; unrecognized fifth context gets no leaf or trace authority.

The stable control reuses one native row per identity; leaf-only uses distinct row per event but no geometry; axis-reuse uses distinct event rows, axes 0,1 again for B. Q4 and axis-reuse produce byte-identical actual A training writer, full logits, CA3 writes, bank/sidecar, and A held physical/score/read receipts on both seeds; owner digests are per-owner restoration pins, not claimed equal across separate runs. B-before free outputs can differ because unused B geometry differs. Thus the comparison is specifically a retention/new-geometry test.

## Actual free expression (two seeds, no repetitions counted as independent seeds)

| Arm | A before B /20 | Retained among previously exact A | A after /20 | B before /20 | B after /20 | All after /40 | Complete 4-context cue sets /10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 10 | 3/10 (30%) | 5 | 0 | 5 | 10 | 0 |
| Event leaf only | 10 | 3/10 (30%) | 5 | 0 | 5 | 10 | 0 |
| Axis reuse | 16 | 6/16 (37.5%) | 8 | 0 | 12 | 20 | 0 |
| **Q4** | **16** | **14/16 (87.5%)** | **18** | **2** | **19** | **37** | **8** |

Q4 seed 3233: after A 9/10, after B old 8/10 (7/9 exact retained plus one recovered), new 9/10; 17/20 final and 3/5 complete four-context sets. Seed 3251: A 7/10, after B old 10/10 (7/7 retained and three recovered), new 10/10, 20/20 final and 5/5 sets. Combined 18/20 old includes four recovered earlier incorrect facts; distinguish from retention 14/16. Prior to B, 2/20 new context answers were already coincidentally exact in Q4, without native acquired B leaf/trace authority; therefore 19/20 final must not be described as 19 newly acquired from zero. A pairs 7/10→9/10 and B pairs final 9/10. Axis-reuse matched A pair count 7/10 but final A pairs 0/10.

## Mechanical and diagnostic findings

- Each event arm has 20 distinct acquired rows, all 20 unique native trace states per owner (40/40 across seeds). Stable control has five shared rows per owner, all ambiguous after A/B (10/10, 230 ambiguous capture events). Row isolation alone does not solve free expression.
- Actual same-anchor off-diagonal Q4 maximum 6.94e-18 across the 10 stable anchor/seed groups, each four physical context vectors. The downstream SLL 516D features are not orthogonal: mean final same-cue four-context pair cosine (60 comparisons/arm) Q4 0.4573, axis reuse 0.6139, event-only 0.99825, stable 0.99837. Q4 A-feature before/after B mean cosine 0.9778 and 0.9843 per seed; 17 eventful matched observations total.
- Frozen A training-feature diagnostic (no protected held features or new control): the mean B-induced same-cue competitor margin change was **+0.3262, +0.3213** for Q4 versus −0.1502, −0.3708 for axis-reuse and −0.8010, −1.0123 for leaf-only. Derived from actual full-vocab native CE and rank-one updates, not inferred from accuracy. Worst competing margins still decreased on 24/40 frozen A sources under Q4; old features are frozen for this diagnostic and not a causal held-state certificate. Mean content-over-EOS margin improved in every arm; that is not sufficient for choosing the correct content.
- All three residual Q4 final errors are rank-2 actual full-vocabulary target decisions and all terminate with learned EOS. Target-over-EOS margins +2.6387, +1.9143, +0.9620; target-over-winning-rival margins −0.2845, −0.3029, −0.1477. In seed 3233 both retained misses belong to the same cue Ivy, and the third is a B miss Mia. This localizes remaining problem to content-vs-content competition, not lack of the learned STOP mechanism.
- Current query context and stored first-source context revocation: 16/16 deny native row/trace authority. 14 unrelated sibling physical/score/owner byte-exact checks; two stable shared-row collateral denials. All 12 event-arm sibling checks exact. All 40 ordinary negative panels (including explicit witnessed fifth context with no axis) deny native row/trace authority. 60 pre-B event-arm unacquired B reads have no selected native row or unique trace. Denial refers to native authority, not guaranteed textual abstention.
- Event rows add 15 native FP32 attractor+SDR+salience rows per owner vs stable (15×(64+2048+1)×4 =126,780 bytes for those tensors only; does not include metadata/native trace banks or total process memory). Geometry itself adds no learned weights.

## Verification

8/8 complete independent evidence audits. 9,600 training and 4,391 evaluation physical ticks = 13,991; 960 actual native CA3/trace captures; 552 free panels; 2,995 full vocabulary score vectors =150,519,715 scalars; 102,750 typed arrays verified. Eight raw receipts 1,220,363,373 bytes packed into 467,128,781 bytes (−61.72%); 8/8 archive unpack byte-identical with original SHA. Exact shared Wave4 smoke 895/895, Q4 source/schedule/geometry/revocation unit tests 4/4. Raw archives, independent audit, frozen-feature diagnostics, aggregate and test receipt under `evidence/`.

**Decision:** qualified isolated four-context experimental candidate; strong native evidence for joint event split + Q4 geometry, not universal memory capacity, not autonomous context derivation, general inverse/chain reasoning, sleep/SWR retention, G3, CUDA, or a full release. No default hooks or main/sharing branch edits. Next priority is actual native content-vs-content credit stabilization under additional contexts, not lowering EOS credit further. See [NEXT](NEXT.md) and [Research](RESEARCH.md).
