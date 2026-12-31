# P112 — learned source concordance rather than random memory injection

Base Wave16: whole-Gram sham failed to demonstrate reproducible specificity
for fixed random HKB projection. New hypothesis: learn a 64D readout map
from independently typed source observations to actual frozen Flat sensory
representations, then test whether retrieved M content causally aligns
physical response with independently observed source phrases. This is a
small authored two-axis measurement world (trend and warning), not general
semantics, speech, or endogenous physiology training.

Four state combinations, train only three combinations on four disjoint
source wording families; no held query, unseen fourth combination or target
response in the operator. Fit additive ridge to unit actual BPE-source
vectors, fixed regularization .1, fixed gain .5. Two other source families
are evaluator calibration only, including all four states. Four held
families use new wording and neutral questions with no state labels.
M stores actual independently declared HKB observations and revisions
for one addressed subject (two groups per revision); fixed Θ learns from
the source pairs, not from held physical responses.

Actual Flat 2×128 CPU seeds 10201/10211/10223. Same-owner exact runtime
state/RNG restoration every arm; learning and writes disabled.
Arms: stock neutral query, learned bound M, whole-Gram-matched sham
of same learned readout relative to all neutral query vectors (no held
response information), fixed random Wave16 code, and direct-source
positive control (independent held statement mixed into neutral cue at
same norm/gain, only in that comparator).
Eight actual ticks per evaluation; calibrator uses direct-source physical
responses in two calibration families only, independent of bound/sham.
Measure router, gating, spikes, Mesh, L5 four-state nearest direct-source
centroid (ties refused), held unseen fourth separately; signed cosine
of within-family pairwise physical state differences against actual
source-control differences. Check positive control, exact same cue stock,
revocation→exact stock, 256/512 M parity, FP64/full-native-FP32 Gram.

Advancement requires direct control ≥12/16 correct Mesh on every seed,
learned bound at least +2/16 Mesh correct over Gram sham on every seed,
no additional wrongs, and higher median held signed Mesh concordance
on every seed (including novel combination). No tuning gain/threshold
or dropping seeds. Negative result is useful; no runtime activation,
no semantics claim from diagnostic classifier.
