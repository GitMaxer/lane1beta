# V675 — current-state affine terminal margin repair

Status: detached research candidate only. No native default, no release, no
master checkpoint changes. One reconstructed organism, seed 6741, same V674
IUPAC Br/Kr/Rb/Y facts and predeclared train/held-out prompts. No answer lookup
or stopping override. Full 50,257-token competition, free generation cap 8.

## Why this experiment

V674 independently failed despite 33/33 actual local credit operations. The
raw EOS direction cone was defined on earlier and sequential teacher states;
it did not guarantee the margins on the resulting physiological state.
The phenotype was late STOP loss, not lack of events. We reconstruct the
same teacher wave and recapture **current** physical states. Only K canonical
and B alternate known training prompts, and T four explicitly taught
refusals, are allowed in the fit; R/S/U/V/L/M never enter this fit. T is a
lesson, not a source fact; no source observations are fabricated.

Motivation: [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html)
restricts update directions to protect prior behavior; [Gradient Episodic
Memory](https://papers.nips.cc/paper_files/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html)
uses constraints to mitigate forgetting. This probe is not a reproduction
of either algorithm and it is not itself newly demonstrated local learning.

## Mathematical test and implementation

For eventful current physical feature x_i, STOP sign s_i=+1 and CONTINUE
sign s_i=-1, let r_i denote the exact float64 full-vocabulary target-vs-EOS
margin for CONTINUE, or EOS-vs-highest-content margin for STOP. Change only
the EOS column by delta, freezing every content column and the entire
physiological owner. Require

    s_i x_i^T delta >= 0.05 - r_i
    minimize ||delta||_2^2 / 2

The correction lies in the span of signed read rows. SVD reduces the
optimization to that span; a linear-program feasibility check precedes the
minimum-norm quadratic objective. An infeasible constraint set may expose
an independently checked nonnegative Farkas witness. The same bounded budget
for both candidates is the sum of actually applied EOS local increments in
the matched replay, 1.3707936764 (not a wall-clock, energy, or equal-update-count
claim). Independently recheck the *rounded* correction, its norm and all
selected margins before performing any candidate generation. No held-out
observations select the solver, floor, budget, or fitted direction.

Two preregistered arms: all training roles; known roles plus already-positive
refusal CONTINUE (omits all four refusal STOP rows). Both use the same
snapshot, budget, objective and floor; they are not equal-norm controls.
Candidate source gate is independently recaptured on actual native K
teacher sequences. Native free generation has no knowledge of the target
or the fit constraints. Exact within-run anchor and original root rollback.

## Evidence

Matched source wave: 148 physical ticks, 33/33 actual credit updates.
Historical V674 projector/mesh/router and source hashes, local credits, pair
receipts, source gate and all 80 raw free result rows reproduced; whole
historical owner digest differs, so no claim of cross-run full-owner identity.
Exact within this run. Source gate rejects original wave (8/9); canonical
Rb true terminal margin -0.1295763964.

Current train recapture: 42/42 actual teacher rows (210 physical capture
ticks), 30 CONTINUE and 12 STOP. All 30 content-vs-other-content margins
already positive. Six negative role margins, **all STOP**: Rb K and B
(-0.1296, -0.2532), and four T lesson completions (-0.3734, -0.3544, -0.6217,
-0.6247). The full-row affine system has rank 42, feasible at rounded norm
0.3628743463 (26.47% of budget), minimum selected margin 0.0500000007.
Known-role comparison rank 38, norm 0.1515781353, minimum selected margin
0.0500000063; refusal STOP intentionally unconstrained. Both are detached
post-wave diagnostic fits, not online plasticity demonstrations.

| Actual free result | Pre | Post uncorrected | Known roles + CONTINUE | All train roles |
|---|---:|---:|---:|---:|
| Canonical K | 4/4 | 3/4 | 4/4 | 4/4 |
| Trained alternate B | 4/4 | 3/4 | 4/4 | 4/4 |
| Held known R | 4/4 | 3/4 | 3/4 | 3/4 |
| Held known S | 4/4 | 2/4 | 3/4 | 3/4 |
| All known | 16/16 | 11/16 | 14/16 | 14/16 |
| T taught refusal | 0/4 | 0/4 | 0/4 | 4/4 |
| U unseen absent | 0/4 | 0/4 | 0/4 | 3/4 |
| V unseen absent | 0/4 | 0/4 | 0/4 | 0/4 |
| L low-range unseen absent | 0/4 | 0/4 | 0/4 | 0/4 |
| M low-range unseen absent | 0/4 | 0/4 | 0/4 | 2/4 |
| Held absent total | 0/16 | 0/16 | 0/16 | 5/16 |
| Canonical protected source positions | 9/9 | 8/9 | 9/9 | 9/9 |

Rb canonical true STOP independently read after correction: +0.1514178448
(all roles), +0.1640623012 (known roles only). All nine source positions
remain positive under both interventions. The broader learned refusal
behavior requires including actual refusal terminal constraints, not just
fixing source completion. Source gate admits both, but it does not certify
broader behavioral retention or unknown generalization.

Negative results must remain visible: R-37 and S-37 both generated
"R don't know." even under the full repair; U-76 generated "'t know.".
V-81/82/84 and M-29 produced "I don't know.." (extra punctuation, incorrect).
V-83 produced "."; all L cases and M-30 produced "'t know.".
No success from partial text, token cap, or immediate EOS. The 5/16 held
absent result does not show general knowledge-boundary recognition. New
organisms and roster-reversal are still required. Correction preserves
content weights but does *not* preserve every free content trajectory.

152 actual free rollouts, 706 native decision reads, 2,599 physical free
ticks plus the separate current teacher capture and 148 replay ticks. Actual
raw outputs and source/full-vocabulary receipts are stored in seed-6741.json;
archives bind the train-only features to their physical receipts. Independent
verification reruns V674 receipt checks, verifies archives, rounded affine
bounds and candidate raw decision scoring in VERIFIED.json. 55 selected
tests pass (TESTS.txt); not claim of full-suite/G3/GPU/energy qualification.

## Next V676

Diagnose actual first divergent content/termination positions with frozen
owner and W from this result. The surviving failures divide cleanly:
multi-BPE known Rb loses its second symbol token in held forms; L/U may
begin with a refusal fragment; V/M can correctly pronounce the refusal yet
emit extra punctuation. Test whether a train-only second-role/terminal
reconstruction across distinct calibration forms generalizes to a new
withheld surface and reversed equal-size source roster. Do not select
corrections by the held labels above. Move to a native bounded local
boundary-credit update only after the current-state diagnostic transfers on
an independent owner. Preserve strict source and actual free behavior gates.
