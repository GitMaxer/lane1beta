# Reading Frontier 03.3.3

[Design fixed before native measurements](https://github.com/GitMaxer/lane1beta/blob/7d69d39470c02720344fa98f467385477c791514/reports/research/frontier0333/README.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52489944821)
· [03.3.2](../frontier0332/RESULTS.md)

## Two independent queries about one fact

For the scene “John wears black and Mark wears white” the two matched
questions ask which color John wears and who wears black. They are generated
independently from the same restored owner. No answer is passed between
them. The correct reverse prompt is fixed in the protocol, so reciprocal
accuracy measures two correct directions. It does not measure chaining
through a generated answer.

A scene contains two facts. We vary both the assignment and clause order.
Each scene is queried once for each of the four possible cues. The full
design uses 16 questions per family, 8 reciprocal pairs and 4 scenes.
Unaided exact generation of a color and a name from different questions
does not by itself establish the relation. We also count exact results on
both assignments of the very same question and complete scenes. A system
that always prefers the same answer for a cue cannot pass such a swap pair.
For the order check we count changes in the entire emitted ID sequence.

## The controlled adapter

A previous scaffold accepts two parallel clauses of equal word length and
two separated varying spans. Each span is one word and can have several
BPE tokens. An immutable local event bank stores two links per assertion.
The adapter encodes the four spans, including the potential answers, for
address matching. It scans every question word against both roles using
the same cosine criterion. Only a single unique row and role are eligible.
The direction is inferred from which varying role matches the question.
There is no general syntactic analysis, inference of unstated roles,
coreference resolution or persistent write.

For ordered clause traces let a and d be the two observed associations.
Let b and c exchange the second slot, with a,b in the first row and c,d
in the second. The four traces always encode complete clauses. For the
first assertion the two directions are

    left  = (a+b-c-d)/4
    right = (a+c-b-d)/4
    mixed = (a-d)/2 = left + right

The second assertion negates both effects. A question naming the left role
reads the right effect. A question naming the right role reads the left.
No hypothetical clause is stored as a fact. Whole-clause contrasts use
words in the prompt. No projected answer label, output column, teacher
prefix, vocabulary filter or reranking step enters the adapter.

Let u be the original unit decoder query and P(x) its tangent projection
x − u(u·x). Match the event length to ||P(mixed)||. Revert to the question
cue when the requested projection has length at most .02 or the budget
vanishes. The signed residual is .25 P(question) ± .25 event. Normalize
the result back to the original norm. Dual and flipped preserve the event
term's magnitude, while the combined rotations can differ. The auditor
checks the parallelogram identity using both residuals and the question norm.

Both directions use the same event table construction. In the 03.3.2
formulation a reverse question without a recognized carrier had only the
question cue. The new forward and reverse controls correspond to the older
computations when the input addresses match. The new curriculum differs
from the older color-only training. All comparisons of performance are
within the new run.

## Native controls

Four isolated Linux CPU workers each create one fresh 4×256 native Flat
owner. Each worker uses a single Torch thread and monitored time and RSS.
The workflow checks the runtime, BPE assets and capture dependencies against
the pinned sources. Every observed decision uses the full ordered 50,257
outputs, the native greedy route with one recovery window allowed, and a
two-token limit. The capture checks the first distribution against the
projection of the physical read, event receipts, clock and state restoration.
The hook additionally checks the actual query, norm and agreement of tokens,
raw prompt, preparation and CA3 poles across interventions. No raw activity
vectors are exported.

Each word gets two isolated repetition templates in training. The seen probe
uses template 0 and the held-out probe uses template 2. Passing both marks
a word as ready. For a direction to be ready both possible spoken words
must pass on that owner in that phase. A ready word can be emitted in these
controls. This does not establish semantic knowledge. A failure says only
that the specific lexical test failed. The expanded phase rehearses all
original words as well as introducing new words. Changes cannot be uniquely
attributed to adding words.

Lexical probes repeat after each panel with the adapter inactive. Their
entire captures must match. These controls check restoration within phase.
The original wear panel is also re-evaluated after further training. This
is the cross-phase test. Neither measures a durable autobiographical memory.

Each of six negative prompts is run twice after expansion. A duplicate
slot value or unsupported format falls outside the two-difference scaffold.
Missing and competing matches within a valid scaffold should preserve
question-only behavior. The unscored negative observer uses a fixed dummy
reference to satisfy the native capture API. Its target statistics are
discarded. A fallback is safe here if selection is withheld and the control
capture matches. This does not guarantee silence, a correct response to an
ambiguous question or appropriate linguistic uncertainty.

## Separating addressing, speech and physical evidence

- The address requires both the correct source role and the correct row.
  The flipped arm uses the same address before the negative sign.
- Exact requires the intended first token, learned EOS and no absent
  decisions. An absent first event gives no observed rank, margin or read.
  A correct first word without EOS is a termination error.
- The full margin compares the target with the best other token. The
  pair gap compares the target with the other possible answer from the
  same scene. Compute it only after generation as the dot product of the
  physical read with the difference of the two frozen projector columns.
  This offline diagnostic cannot turn an error into a hit. For example a
  correct preference among colors can coexist with a name winning globally.
- A descriptive orientation check counts positive pair gaps in both
  assignments of the same question. Dual-minus-flipped and dual-minus-query
  gap changes use only joint first events. All scores remain paired by key.
- For lexical proximity, compare the state to the held-out lexical probe
  for the intended word and its alternative. Ties at 1e−10 or less and
  missing comparisons are separate. A failed lexical probe can still yield
  an observable state. These states are references to prompts, not ideal
  semantic prototypes.
- Geometry rows compare a base prompt with reordering alone, property
  exchange alone, both and its inverse question about the same assertion.
  The threshold for a strictly smaller distance is 1e−10. Inverse questions
  have different expected tokens. Closeness alone is not a success test.

## Reproduction and limits

Extract the four artifacts of run 52489944821 into directories named for
their seeds. Run the following in a checkout of this PR from the repository
root. Only the original workflow requires Torch.

    python -m unittest discover -s tests -p 'test_frontier_bidirectional*.py'
    python -m tools.probes.frontier_bidirectional_audit 1885/geometry.log 1886/geometry.log 1887/geometry.log 1888/geometry.log > audit.json
    python -m tools.probes.frontier_bidirectional_tables 1885/geometry.log 1886/geometry.log 1887/geometry.log 1888/geometry.log --out reproduced

Each job emits 493 FRONTIER0333 records. Inspect start.source, labels.mapping,
train, lexical, block and end for the curriculum and owner receipts. Case
records include output, decisions, exact, eventful, eventless, ticks, frames,
ca3, rank, route, gap, to_target and to_foil. Geometry records contain all
four contrasts. Negative records include both free observations. Repeats
check full within-owner equality. The offline auditor checks completeness
and consistency. It cannot verify the authenticity of arbitrary logs or
recover unreported vectors. Repeated prompts share owners and lexical
histories. All numerical comparisons are descriptive.
