# Frontier 03.3.6 · When to continue and when to stop

[Protocol](README.md) · [Measured tables and individual cases](MEASUREMENTS.md) · [Rebuild and exclusions](METHODS.md) · [Run index](runs.csv)

**Focusing the second input passed the predeclared assisted speech test.**
Weighting the second synaptic update alone had a smaller effect and failed
the role coverage criterion. An extra teaching window recovered activity
but added no exact responses over the combination at ceiling.

## What changed

On decision two only, move the 64-dimensional mixed input toward the
active phase direction, preserving its norm before temporal encoding.
Use the same transformation during teaching and assisted evaluation.
For the separate credit intervention, multiply the native projector
update by 1.5 on a continuation and 0.5 on a stop at this position.
Skipped writes stay skipped. No changes to the production tree or
saved weights. All 50,257 IDs compete at every eventful read.

Each row covers three newly trained CPU Flat 4×256 instances, with 18
matched requests per instance. Exact means the two requested IDs followed
by an emitted EOS, within three decisions. The last three columns use
the same prompts and trained instance. Quiet replaces the second query
by neutral, roll shifts its coordinates by one and hold keeps the second
query active at decision three.

| Vocabulary | Intervention | Exact | Ordinary | Silence | Quiet | Roll | Hold |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Reference | 0/54 | 54 | 54 | 0 | 0 | 0 |
| Original | Credit | 5/54 | 54 | 54 | 0 | 0 | 5 |
| Original | Focus | 54/54 | 54 | 54 | 0 | 0 | 31 |
| Original | Both | 54/54 | 54 | 54 | 0 | 1 | 34 |
| Original | Both + recovery | 54/54 | 54 | 54 | 0 | 1 | 24 |
| Replacement | Reference | 0/54 | 50 | 54 | 0 | 0 | 0 |
| Replacement | Both | 54/54 | 54 | 54 | 0 | 0 | 26 |

The credit-only gains were 0, 4 and 1 by seed, with 1, 0 and 4 complete
triples from person, color and object cues respectively. Focus and both
passed on all three seeds with all three roles represented. With focus
already at ceiling, there is no incremental exact gain attributable to
credit. The [replication](TRANSFER.md) tested only reference and both.
It replaced all nine lexical items and retrained on the same structure.
Seeds and prompts are repeated across conditions. These are small paired
panels, not 54 independent trained speakers per row.

![Outcomes by seed, role and control](continuation.svg)

## A concrete trajectory

For “North. Give the color and then repeat John now?” the [reference
instance](receipts/1910-reference-speech.csv) emitted black, black, EOS.
This was the only wrong second word among the 54 reference requests.
The other 53 stopped after the correct first word. The [focused instance](receipts/1910-focus-speech.csv)
emitted black, John, EOS. On that same focused speaker quiet and roll
both produced black, EOS. Hold produced black, John, John and exhausted
the budget. The [replacement speaker](receipts/1913-combined-speech.csv)
produced blue, Alice, EOS for the corresponding question about Alice.
Search the speech ledgers for key `two.0.0.0.1`.

Quiet and roll keep the first physical read. Their losses show dependence
on the second query. Hold preserves both lexical decisions. Its losses
show how much the neutral release contributes to stopping. The neutral
input is an external timing prior. It does not force the decoder to stop.

## Localizing the change

Continuation teaching had 270 scheduled opportunities in each row.
Correct counts predictions **before** the local update, restricted to
eventful calls. Margin is the median target minus EOS score at free
assisted decision two, conditional on a correct first ID and a physical
second event. This is a different quantity from the teaching margin
against the strongest other token.

| Panel | Condition | Writes | Credit ticks | Correct | Free reads | Margin |
|---|---|---:|---:|---:|---:|---:|
| Original | Reference | 178 | 712 | 9 | 54 | −2.053 |
| Original | Credit | 205 | 820 | 39 | 54 | −1.075 |
| Original | Focus | 201 | 804 | 72 | 54 | +1.497 |
| Original | Both | 200 | 800 | 105 | 54 | +2.490 |
| Original | Both + recovery | 248 | 1,160 | 142 | 54 | +2.669 |
| Replacement | Reference | 175 | 700 | 7 | 50 | −1.949 |
| Replacement | Both | 190 | 760 | 88 | 54 | +2.170 |

For focus, the median cosine of the teaching mixture to the current
continuation direction rose from 0.6135 to 0.9857, retaining 0.9856
after the temporal codec. The corresponding stop cosine rose from
0.3583 to 0.9778. The effect includes the direction to stop.
Credit alone produced more writes than focus alone, yet achieved fewer
exact continuations. Counts of physical writes cannot explain the
ordering here. Differences between separately trained trajectories
also include downstream effects of changed states. Teaching-only and
read-only contributions remain unresolved.

## Scope of the evidence

- The stock speaker without the external plan completed **zero** doubles
  in every condition. Stock focus and both also had zero exact ordinary
  responses in the primary panel. No model learned autonomous fact recall.
- The six associations are supplied to an external role memory. The first
  word uses this memory. The second repeats a word visible in the prompt.
  All test pairs cross classes and were absent from the same-class Echo
  lessons. Each word was familiar. A test of two independently retrieved
  facts must remove both answer words from the query.
- Across all arms, rechecks and fallback cases, 4,704 free responses ended
  in 4,162 learned stops, 446 budget failures and 96 missing events.
  An emitted EOS may still be premature. The 9,450 teaching decisions and
  105 repeat checks are separate. All repeats matched. Rechecks test
  restoration over evaluation, without intervening new learning.
- All six jobs of the initial replication failed the post-stock owner
  check. [Their 564 partial outputs](excluded.csv) remain separate.
  The [diagnostic correction](TRANSFER.md) retained the guards. The
  15 primary jobs and six fresh corrected jobs passed. This is CPU
  research evidence only. No GPU or deployment qualification.

The next discriminating test is to pair the aligned rotation with a
turn of identical angle and norm orthogonal to the active tangent.
Cross this with teaching versus reading and a second fact whose value
is absent from the question. Keep missing activity, wrong words and
failed stopping visible as distinct outcomes.
