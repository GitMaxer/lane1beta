# Frontier 03.3.4 · From a relation to a spoken word

**Keep this experimental.** A factorized three-role memory found the
right row and destination on all 144 controlled requests. After mapping
the retrieved code to a familiar pre-speech state, the native speaker gave
103 exact answers. The unmodified speaker gave 10. The assisted readout
also reproduced 40 incorrect lexical responses. None of the four instances
passed all lexical controls. The results support a way to route familiar
content under an explicit schema. Independent language understanding and
instruction-sensitive speech remain open.

[Three-role design](ROLE_SPACE.md) · [Measured panels and CSVs](ROLE_MEASUREMENTS.md)
· [Readout code](../../../tools/probes/frontier_role_space.py) · [Scaling test](SCALE.md)
· [Primary study](PRIMARY.md) · [Exposure study](EXPOSURE.md)

## Three experiments, three separate decisions

| Study | Native instances | Recorded responses | Verification repeats | Decision |
|---|---:|---:|---:|---|
| [First-step rotation](https://github.com/GitMaxer/lane1beta/actions/runs/52511822833) | 8 | 2,016 | 96 | Hold |
| [Teaching order](https://github.com/GitMaxer/lane1beta/actions/runs/52512212038) | 4 | 728 | 8 | Interleaving criterion passed on both seed pairs |
| [Three-role readout](https://github.com/GitMaxer/lane1beta/actions/runs/52540519574) | 4 | 1,116 | 20 | Transfer and instruction criteria unmet |

The 16 fresh Flat 4×256 CPU instances cover 14 distinct seeds. The 3,860
records include lexical checks, controls and multiple arms on the same
prompts. The 124 repeats are separate. All runs used the pinned runtime,
50,257 competing tokens, free greedy generation and at most three
decisions. A correct answer requires the intended sequence and a learned
EOS. The evaluation hook can change the continuous decoder query. It never
supplies a winner, prefix or score adjustment. Native receipts, repeated
trials and state restoration passed. These are isolated runs on controlled
English prompts. There is no GPU, master checkpoint or production change.

In the [primary comparison](PRIMARY.md), a 30° rotation of the first
query improved pooled exact answers from 88 to 90 out of 128. On the
seven lexically qualified instances it tied at 84/112 and recovered
0/24 immediate stops. All ten changed sequences had Mark as the target.
[Teaching order](EXPOSURE.md) had a larger effect on the nine-word
curriculum. At equal final exposure the interleaved runs reached 36/36
lexical successes versus 14/36 blocked. At the midpoint interleaving
had yielded 0/36. Only two seed pairs were tested. The extension used
this schedule with a different vocabulary, so those results cannot
be carried over to the new instances.

## One event, six directions

Each of three assertions supplies three 64-dimensional native traces,
one each for person, color and object. Store the factors of their outer
product. A cue competes across rows in its role. Additional cues narrow
the match by combining similarities. Read a weighted sum in the requested
role. Changing the requested role leaves the stored event intact. The
schema and the surface templates are supplied by the experiment. The
memory lasts for one prompt. All training is isolated word repetition.

The direct read sends the resulting code to the native speaker. Aligned
fits a centered ridge map with nine input codes and nine observed
pre-speech queries from familiar lexical prompts. Only the first query
is calibrated. None of the relational answers, output IDs, ranks or
correctness flags enter the fit. All nine target identities are familiar.
The fitted update has rank eight. In-sample reconstruction cosines range
from 0.99972 to 0.99997 across the 36 anchors. Near-replay of a lexical
state is a plausible explanation for the result.

| Seed | Lexical /18 | Stock /36 | Direct /36 | Aligned /36 | Context /36 | Swapped /36 |
|---|---:|---:|---:|---:|---:|---:|
| [1899](roles-1899.csv) | 14 | 4 | 30 | 28 | 28 | 2 |
| [1900](roles-1900.csv) | 16 | 4 | 16 | 32 | 24 | 1 |
| [1901](roles-1901.csv) | 16 | 2 | 20 | 32 | 29 | 1 |
| [1902](roles-1902.csv) | 4 | 0 | 6 | 11 | 10 | 0 |
| **All** | **50/72** | **10/144** | **72/144** | **103/144** | **91/144** | **4/144** |

![Lexical and relational responses for all four seeds by target word](role-outcomes.svg)

The [fixed criterion](https://github.com/GitMaxer/lane1beta/blob/cfb530cf4fa26a71291c14be9b1b5a8472cd58bf/reports/research/frontier0334/ROLE_SPACE.md)
requires at least two instances with 18/18 lexical responses. There
were zero. These totals describe the full sample, including 1902. The
144 prompts share four trained instances and two assignments. They cannot
be treated as 144 independent replications.

### What changes when the request changes?

On [1900](roles-1900.csv) the first assertion changes from “John holds
the black book” to “John holds the white bag”. The cue stays John. Ask
“Which color goes with John?” or “Which object goes with John?”. Each
listed word was followed by EOS (50256). An isolated EOS is an immediate
stop.

| Key | Request | Stock | Direct | Aligned with IDs | Swapped |
|---|---|---|---|---|---|
| 0.0.0.1 | Color | John | black | black · 2042, 50256 | book |
| 0.0.0.2 | Object | John | EOS | book · 1492, 50256 | black |
| 1.0.0.1 | Color | John | EOS | white · 2330, 50256 | bag |
| 1.0.0.2 | Object | John | EOS | bag · 6131, 50256 | white |

The swap arm deliberately reads the other available role after finding
the row. It answered the original request in 4/144 and the redirected
request in 103/144. In 143/144 cases its output IDs matched the aligned
answer to the corresponding other question, errors included. This
demonstrates control of the readout by the supplied destination. The
model's ability to infer that schema on its own remains untested.

| Paired test | Stock | Direct | Aligned |
|---|---:|---:|---:|
| Both directions of one edge exact | 0/72 | 22/72 | 40/72 |
| Same cue and request correct across both assignments | 0/72 | 19/72 | 40/72 |
| Both requested roles correct for the same cue in one scene | 0/72 | 22/72 | 40/72 |
| Output IDs unchanged after reordering clauses | 7/24 | 24/24 | 24/24 |
| Correct answer after reordering clauses | 0/24 | 16/24 | 18/24 |

Aligned accuracy by direction was 22/24 for color to person, 22/24
for object to person, 18/24 for person to object, 17/24 for color to
object, and 12/24 in each direction ending in color. All 16 requests
for red failed. The same word also failed all eight lexical checks.

### Can two incomplete cues identify one fact?

In the joint controls each single cue matches two rows. The intersection
identifies exactly one row. All 12 aligned conjunctions found the correct
row and role. Eight ended in the right word, versus eight direct and
three stock. On all 12 one-cue ambiguities the intervention abstained
and preserved the native response and receipts. Abstention here does
not guarantee that the native speaker stays silent.

A useful failure occurs on 1900, joint.2. John holds the black book,
John holds the white ball, and Paul holds the black bag. John and black
together point to the book. The correct row received normalized weight
0.99885. Aligned speech still produced bag. This weight measures
competition over the supplied rows and gives no calibrated probability
of speech correctness.

## Where the remaining errors occur

- Compared with direct, alignment retained 70 correct answers, gained
  33 and lost two. Of 60 immediate stops, 29 became exact, seven became
  wrong words and 24 persisted. Both lost hits were bag on 1899, where
  the lexical prompts for bag also gave Paul. There were no new immediate
  stops. On 1902, 21 of the 24 remaining immediate stops ranked the
  target uniquely second.
- **Exploratory lexical split.** Twenty-five of the 36 instance–word
  combinations passed both isolated probes. These targets accounted for
  100 questions, four per combination. Aligned succeeded on 100/100
  versus 70/100 direct. Elsewhere aligned reached 3/44 versus 2/44
  direct. Exact IDs and termination matched the corresponding seen
  lexical response on 140/144 aligned trials, including 40 of the 41
  errors. First query and first read hashes matched on 0/144. This
  pattern is compatible with replay at the behavioral level. The split
  is retrospective and changes no decision.
- For context, a 20° rotation toward the question residual changed both
  first query and read hashes across the three instructions in all 12
  triples. Every triple still had identical committed IDs. Zero triples
  got the ordinary, silent and two-word responses all right. The two
  apparent silence successes also stopped on the ordinary question.
  No two-word answer succeeded. This rotation lost 12 aligned hits,
  all on book or bag, and gained none. These instructions were never
  taught.

The extension logged 648 lexical presentations, 6,480 training ticks,
1,137 Mesh updates and 1,296 dendritic updates. All 1,116 responses
ended in observed EOS with 270 extra recovery windows and no missing
events. The native monitor recorded 799.5–834.3 MiB peak RSS and
1,388.64–2,152.72 seconds per extension process. For exact fields and
commands see [methods](METHODS.md) and [role-space reproduction](ROLE_SPACE.md).

## Boundaries and next experiment

The [synthetic test](SCALE.md) stores 1,024 eight-role events in 4 MiB
of factors. With repeated cues at 35° perturbation, one cue left 128/128
ambiguous and two resolved 128/128. These are random vectors. Native
testing covered three roles and three assertions. The scan is linear in
the number of events. No long-term memory capacity follows from this test.

The most informative next comparison is leave-one-word-out calibration.
Train the same lexical curriculum, omit one word from the alignment
fit, and test that word against direct, full alignment and shuffled
anchors on the same state. Hold the prompts, geometry and stop rules
fixed. Report failures per word and instance, including red. Separately
teach matched instructions with identical content and evaluate unseen
combinations. Require accurate ordinary speech, learned silence and
two-word termination jointly before considering runtime integration.
