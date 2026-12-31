# P103, after P102 — source-side order preservation without an answer key

P102 exposed loss of distinguishability at selected CA3 q and a failed
actor-order operator on native source vectors. Try a *candidate-only*
symbol-to-distributed relation front end on the same recorded BPE inputs.
This is a new detached mechanism, not a new native run, nor independent
corpus validation. No target answer/teacher tokens, native logits or
post-onset features in its input.

Learn from paired source strings only: detect unique minimal contiguous
transposition, discover prefix boundary, shared separator suffix, bridge
length, actor span lengths, and right boundary. Require all fit pairs to
match, no label/answer dictionary. Learn only from two source groups;
validate exact swap on the third before test. Actor pairs held, individuals
may recur. Strict parser keeps observed exact surrounding context. A
relaxed parser keeps learned lengths and separator, flags novel template
context; never grants semantic/factual authority. If more than one distinct
parse exists, refuse. Inspect three unsupported cases separately; a
syntactically valid but unwitnessed relation may be proposed and remains
factually unknown. No reference answer or candidate target enters the
operator. Test leave-template-out separately; do not treat templates as
independent identities.

For two ordered spans with distributed token codes a,b, fixed bipolar role
vector r, and context code c, compute m=c*(a+r*b). Swap is r*m, an exact
involutive distributed transform before retrieval; context, relation and
actor span internal order unchanged. Compare bag a+b (order invariant) and
equal-information concatenated flat actor codes. Widths 64/256/512,
three fixed code seeds, record distinctiveness, paired target recovery vs
18 known geometry candidates and numerical involution error. Swapping
source span tokens is structural supervision, NOT evidence of semantic
understanding, downstream spike behavior, or greater capacity. Compare
wrong-pair fit null and ambiguous multiple-event inputs. No activation.

## First result and bounded follow-up

Initial broad parse rejected all 4 independent validation groups (6/18,
9/18, 9/18, 12/18), because speculative alternative span boundaries
within one event counted as competing exact framed interpretations. Keep
initial results. Follow-up: for strict syntax, require *both* learned exact
outer contexts before declaring a parse, but independently retain evidence
of two disjoint event spans with learned boundary tokens as a conflict
guard. Relaxed syntax prioritizes a fully framed parse, otherwise accepts
only one candidate; novel framing remains explicitly not qualified. This
uses no held target IDs. Re-evaluate the same exposed panel rather than
claiming independent discovery.

## Second exploratory follow-up: source-qualified span memory

Framed parser now succeeds on 72/72 known-template held combinations.
Unknown-template relaxed parsing is only 24/72; strict always refuses.
Add an optional *candidate boundary* memory M, not a third HKB, storing
hashes of spans and independent observed source families. It may break
a segmentation tie only when exactly one interpretation has both
previously witnessed spans. Use frozen syntax parameters and fit
observations only; then add independently held validation-group exact
source pairs, with no test case/target/answer in any update. Re-evaluate
same held unknown templates and track protected known-template outputs.
This is acquisition of structural anchors, not factual authority.
No inference writes, no promotion for this exposed corpus.

## Integrity follow-up, after exposed lifecycle result

The permissive single-candidate fallback admitted 12 wrong parses (all the
held wrapper with two prefix tokens). With validation witness update,
48/72 correct but 12 wrong; multiple-record control was also admitted
with the wrapper never seen in training. Hence NO-GO. Harden the optional
M-assisted route: unfamiliar framing cannot fall back to a lone ungrounded
segmentation; require exactly one candidate whose two ordered spans have
been observed in M. Independently search all positions for disjoint
structural event intervals, not only the known prefix boundary, and refuse
the multiple-event case. Strict framed path unchanged unless it exposes
two disjoint event spans. Rerun the same data; positive result remains
exploratory until new natural families.

The all-position shape-only conflict guard over-refused 2/18 validation
queries per group because a question clause matched the separator suffix.
It prevented the lifecycle run. Narrow the additional guard to disjoint
intervals sharing the exact same bridge or both carrying bridges learned
from fit. Unknown multiple-event relations with different unseen bridges
are not claimed covered. Preserve the negative shape-only outcome separately.
