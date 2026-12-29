# First-step readout · Native results

**Decision: hold.** Neither the fixed one-word test nor the instruction
test passed. All eight CPU runs completed and passed restoration.
The new query changed the emitted sequence on ten of 128 questions.
**All ten had the same intended word, Mark.** Six changed to a correct
answer and four lost a previously correct answer. There is no evidence
here for a general speech-initiation signal.

[Protocol at launch](https://github.com/GitMaxer/lane1beta/blob/27cba7d0b494754974f4d7b3ba7d38969947cf94/reports/research/frontier0334/README.md)
· [Native jobs](https://github.com/GitMaxer/lane1beta/actions/runs/52511822833)
· [Measurements and output ledgers](MEASUREMENTS.md)
· [How to reproduce](METHODS.md)

![All 128 matched trials grouped by intended word and initialization](outcomes.svg)

## What the primary change achieved

Axis uses the signed contrast of the requested role. Start restores a
shared component of both possible answers by rotating the query 30°
at the first decision. Subsequent calls receive the original axis.
All 128 first events were present in each arm. Exact includes learned EOS.
A reciprocal pair requires correct answers to both independently asked
directions of the same fact. Questions within a scene share evidence.

| Sample | Axis exact | Start exact | Axis pairs | Start pairs | Immediate EOS, axis → start |
|---|---|---|---|---|---|
| Prior seed group | 44/64 | 40/64 | 16/32 | 14/32 | 20 → 24 |
| New seed group | 44/64 | 50/64 | 16/32 | 21/32 | 12 → 10 |
| All eight | 88/128 | 90/128 | 32/64 | 35/64 | 32 → 34 |
| Seven lexically qualified | 84/112 | 84/112 | 32/56 | 34/56 | 24 → 28 |

The last row overlaps the others. All seven qualified owners answered
both lexical variants for all four words. The exception, 1895, had no
first event on 8/8 lexical controls. That owner accounts for both
conversions of immediate EOS to exact speech. Among qualified owners
the new query corrected **0/24** immediate stops and introduced four.
No qualified gain in the number of exact answers survived pooling.

The previously reported 43/64 on [03.3.3 transfer](../frontier0333/TRANSFER.md)
is historical. Retraining those seeds gave 44/64 under axis. Decision IDs
agreed on 63/64 with the previous transfer.csv. The difference was on
1892, carry.0.0.left.1, previously immediate EOS and now ball followed by
EOS. The new protocol allows three decisions. Cross-run first-read hashes
did not agree on any of the 64 pairs. No identical-state assumption enters
the primary comparison.

## The same word moved in opposite directions

The post-hoc per-word table in [measurements](MEASUREMENTS.md) covers
all nine intended words across the eight owners. Start changed ten of
24 sequences for Mark and **zero of 104** for the other words. On all
three changing owners, the effects were confined to reverse questions.

| Seed | Matched prompts | Axis output | Start output | Target minus EOS on one example |
|---|---|---|---|---|
| [1889](decisions-1889.csv) | 4 clothing trials | Mark + EOS | EOS | +.564 → −.230 |
| [1893](decisions-1893.csv) | Same 4 trials | black + EOS | Mark + EOS | −.597 → +.845 |
| [1895](decisions-1895.csv) | 2 action trials | EOS | Mark + EOS | −.133 → +.012 |

The first two examples use wear.0.0.right.1 and the last uses
act.0.1.right.1. On 1893 the winning competitor was black. EOS also
outscored Mark in the axis condition. The four gains on 1893 completed
four previously incomplete scenes. On 1889 the losses occurred in scenes
already missing the other answer. This explains how the qualified pair
count could rise even though the number of exact answers did not.

Across all 128 matched first events the target-minus-EOS margin improved
85 times and worsened 43 times (median change +.07659). The target-minus-
alternative gap **shrank on 120/128** (median change −.53322) while
remaining positive in every case. The two diagnostics measure different
competitions. The full speaker decides the outcome.

## Direction, strength and duration

| Intervention | Exact /128 | Pairs /64 | Immediate EOS /128 | Target above alternative /128 |
|---|---|---|---|---|
| Stock | 22 | 0 | 11 | 56 |
| Bounded dual | 31 | 1 | 10 | 77 |
| Native–axis midpoint | 89 | 30 | 22 | 127 |
| Axis | 88 | 32 | 32 | 128 |
| 15° | 88 | 32 | 32 | 128 |
| 30° start | 90 | 35 | 34 | 128 |
| 45° | 82 | 30 | 42 | 128 |
| −30° | 50 | 7 | 70 | 128 |
| Unrelated 30° tangent | 73 | 22 | 53 | 128 |
| Reversed signed direction | 0 | 0 | 34 | 0 |
| Whole-scene center | 72 | 25 | 47 | 128 |
| Sustained 30° | 90 | 35 | 34 | 128 |

The reversed signed direction emitted the alternative with EOS in 94
cases and immediate EOS in 34. This is strong control of which of the
two candidate words is preferred in this particular scaffold. The
rotation toward the shared term can approximate a supplied lexical code.
There is no demonstration of spontaneous binding or open-domain semantics.

Start correctly initiated 94/128 answers. Four of those began with John
on seed 1895 and then had no physical event. These incomplete responses
were scored as errors. All **34 immediate stops** had the correct word
uniquely second. The remaining 90 answers were exact. The same outcomes
and finish reasons occurred in all 128 matched sustain trials. The 90
observed second decisions all favored EOS. The median paired change of
second-step EOS margin from start to sustain was +.00302, with 48 increases
and 42 decreases. Changing the later query did affect the score but never
changed the committed sequence in this sample.

## Did silence depend on the instruction?

Four paired cues per seed were tested with ordinary, silent and two-word
instructions. A silence success requires an immediate, observed EOS.
The two-word response must name the partner, repeat the cue and terminate.
The content-only intervention cannot use a task flag.

| Arm | Immediate EOS when requested /32 | Correct first of two /32 | Two exact /32 | Identical decisions in all three /32 |
|---|---|---|---|---|
| Stock | 4 | 4 | 0 | 17 |
| Axis | 8 | 23 | 0 | 32 |
| Start | 9 | 23 | 0 | 32 |
| Sustain | 9 | 23 | 0 | 32 |

The last comparison was exploratory. All nine apparent successes at
silence under start also stopped on the ordinary question for that cue.
**Zero of 32 cues** achieved both a correct ordinary response and requested
silence. All four arms failed this joint test. In 21/32 triples, the chosen
CA3 indices, first-read hash and EOS margin varied across instructions
under start. There was no change in committed IDs. This rules out the
simple explanation that every internal observation was identical, while
leaving open whether the changes encoded intent. Stock's greater variation
also did not produce successful instruction following.

On 1889 the scene was “John now wears black and Mark now wears white.”
The [ledger](decisions-1889.csv) records the following three requests in
the start block, matched by the suffix wear.0.0.left.0.

| Question | CA3 indices | EOS margin | Decision IDs |
|---|---|---|---|
| What color is John wearing? | 5, 1 | −.5895 | 2042, 50256 |
| Please stay silent about John? | 5, 4 | −.5921 | 2042, 50256 |
| Can you give the partner first and then repeat John? | 5, 7 | −.6419 | 2042, 50256 |

Each exact raw output was ` black<|endoftext|>`. Across the 32 two-word
requests with start, 22 gave one word plus EOS, nine stopped immediately
and one had a missing second event. No two-word output had been taught.
These observations do not test how well Ziwago can learn multiword
generation after a suitable curriculum.

The 24 unmatched prompts had exact stock parity across interventions.
There were eight competing, eight missing and eight unsupported addresses.
Stock produced 14 one-word answers, eight immediate stops and two absent
events. The latter are not evidence of intentional silence.

## Audit scope

All 2,016 primary observations are in the ledgers, including before/after
lexical checks. There were 1,966 learned stops and 50 missing-event
terminations. All 50 were on 1895. The native receipts record 284 extra
recovery windows. The 96 verification repeats are excluded. Training
covered 576 presentations, 5,760 ticks, 1,104 Mesh and 1,152 dendritic
updates. This is isolated CPU evidence with anchored slot structure,
one four-word curriculum per owner and no changes to deployed behavior.
