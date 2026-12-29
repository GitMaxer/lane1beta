# Contextual memory and speech binding · Independent study

This second experiment was designed before seeing the lexical results.
Its different teaching intervention and tasks cannot change the lexical
decision. The memory and instruction controller are external research
components. Only free native speech is scored. No production changes.

## Store the scene separately

Use a frozen memory of four-factor events (context, person, color, object).
Build it from 15 supplied observations after teaching, using 64-dimensional
native input traces only. A matching context and person identify a key.
Require two different observation IDs with cosine at least .95 in each
factor. Reject duplicate receipts, quarantine contradictory keys and
leave single observations pending. Two presentations of the six North
and South facts occur in reversed orders. They are repeated copies,
not independent evidence of truth. East has one unconfirmed fact. West
contains two incompatible values. The frozen array lives across questions
in a single process, outside Flat. No synapse or checkpoint stores the facts.

North binds John/black/book, Mark/white/ball and Paul/red/bag. South
binds John/white/bag, Mark/red/book and Paul/black/ball. A question
contains the context, a cue and a requested role. The assertions never
appear in the evaluation prompt. Jointly address the two known axes
with the 03.3.4 kernel. A context or cue alone is insufficient.

## Teach a temporal code

Use three new seeds 1907–1909. Native teaching has ten exposures each
to nine single-word and nine two-word imitation examples, 180 presentations.
A pair contains two different words from the same semantic class. Every
evaluated pair spans different classes. No evaluated pair, question or
silent response is taught. Empty training responses are filtered by Flat.
An explicit EOS in a training response is forbidden by Flat.

In this separate experiment a teaching hook reads only the sensory
imitation input. It substitutes a dense query at the input of the real
per-token training computation. First use the first input word. For
all later calls use the second input word if present, or a neutral
direction otherwise. Compute the neutral direction by projecting the
input code of “pause” outside the span of the nine lexical codes. Preserve
the original norm. Training retains its native prefix, plasticity and
teacher EOS. Episodic votes during training still use the original query.
Free generation uses the same pinned observer as 03.3.4. No teacher,
forced prefix, token mask, output selection, EOS offset or retry by score.

## Read and test

Use three explicit demonstrations of instruction structure after removing
the role and cue. Their traces are the mean of unit input word traces.
The test adds “now”. Assign soft weights by cosine with inverse temperature
12, minimum .55 and lead .08. These weights mix three supplied maps from
two decoder phases into three directions. Single asks for content then
neutral. Silence asks for neutral twice. Double asks for content then
the cue. The second phase repeats thereafter, including at the third
decision. The controller supplies an instruction prior. Passing this
test cannot establish autonomous grammar. In particular a neutral query
can still produce a word. Missing physical activity never counts as silence.

Use 36 one-word requests, with silence and double variants on the 18
cyclic directions. Use four unscored fallback questions about unconfirmed,
conflicting, missing or competing cues. Score stock with no access to the
external memory, content with a fixed single-word plan, and bound with
soft instruction weights. Also exchange the context on all 36 ordinary
requests and cyclically rotate instruction weights on the 18 ordinary
members of the triples. Score controls against the original request.
Separately score exchanged requests against the other context. Every
instance also receives the 18 isolated imitation prompts unassisted,
assisted and on an identical assisted recheck. Keep 336 responses and
five repeats per instance. Count every stop, missing event and fallback.

The primary instruction endpoint is all three responses exact for the
same cue. A limited success requires more complete triples than both
stock and content on each instance, at least one per source role on
each, no lost exact ordinary answers against content, better ordinary
accuracy than the rotated control on its matched subset, and exact
stock behavior on all fallbacks. Separately require more correct ordinary
responses than stock and exchange on each instance, and more correct
redirected than original requests under exchange for context dependence.
Require full state restoration. Report every instance and any failure
regardless of isolated imitation accuracy. No installation decision.
