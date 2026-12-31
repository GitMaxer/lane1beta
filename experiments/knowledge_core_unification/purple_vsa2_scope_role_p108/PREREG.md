# P108 — role orientation vs mention topology, independent authored BPE corpus

Wave15A found passive alias (126/144) and native generic role swap failed;
P103 structural swap alone is not agency. Test a new English authored panel
with exact original GPT2 vocab/merges verified by SHA, pure offline BPE
implementation cross-checked against all 75 P89 actual encodings. This
is not native Flat, no weights, no physics. Keep split name groups and
verbs/templates disjoint. Fit active/passive orientations and explicit
unknown controls; independent calibration selects confidence/novelty
thresholds with zero accepted wrong/unknown, then held frozen evaluation.
No role/correct target given at inference. Two mention candidates from
source-qualified independent name-only token signatures M (explicitly
external typing input); test names acquired independently of their held
sentences, no role evidence in M. Frozen M lacks held names, so fails
before orientation. Compare active/passive, hard topology negatives (and,
beside, use of by/auxiliary with different sense, relation involving
a third mention, quotation/negation, lexical ambiguity). Distinguish
correct, wrong, refused and false confident; require zero false on held
to consider further research, no native activation.

Fit distributed HD role-context features binding token cues to relative
span windows, plus simple same-width lexical hash and direct exact sparse
context baseline. Ridge predicts three classes (first agent, second agent,
ambiguous/unknown), no semantic authority and no answer labels beyond
external fit/cal orientation. Hyperparameter and validation gates chosen
only on fit/cal; no test adjustment. Compare fixed Θ with learned name
anchor acquisition M and unchanged prior names. Report each feature
family and width 64/256/512 with deterministic seeds.

First run: exact assets matched all P89 input token IDs only after the
Flat-style leading blank (fixed before measuring). All test names absent
from frozen M; independent name-only anchors enable typing. Most
64/256/512 panels accept some hard unknown/scope cases even after calibration.
No qualification. Add exact sparse feature control and novelty threshold
(nearest observed positive fit feature); this exploratory follow-up reuses
the exposed panel. Additional view separates known orientation from
external-fact eligibility; dream/negated/reported clauses can have clear
grammatical roles but must not be interpreted as externally witnessed facts.
