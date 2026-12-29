# Secondary experiment · Controlling exposure

The prior nine-word stage failed all 40 lexical probes for the last
five words. The first four words had 30 presentations each and the next
five had 12 each. This separate experiment holds final lexical counts
constant and tests the timing of introduction. It cannot change the
03.3.4 primary decision.

Two new seed pairs, 1897 and 1898. Use one fresh native owner per order
and seed. Both orders receive 162 lexical presentations in six waves
of 24, 24, 24, 30, 30 and 30. Each of the nine words is presented nine
times with each training template. Evaluate a seen and a withheld prompt
for all words after 72 and 162 presentations. Full vocabulary, standard
native teaching, unchanged weights during evaluation and no relational
examples in training.

- Blocked begins with the original four words, 18 presentations each,
  then presents only the five new words 18 times each.
- Interleaved rotates across all nine words from the beginning with
  eight presentations each at midpoint and ten more by the end.

Measure initial and final exact lexical responses by word group, gains,
losses and missing events. At the end, evaluate axis and first-step start
on all 64 primary expanded prompts of 03.3.3, both clause orders, both
assignments and both directions, on each nine-word owner. Repeat the
lexical panel with inactive start. Compare all owners including failures.
Report old and new targets separately. Staging changes recency and
rehearsal together. An interleaving benefit requires more exact final
lexical probes on both seeds with no reduction on either word group on
either seed. The seed match is for the initialization procedure, with
no assumption of byte-identical exported state across machines.

## Result · lexical benefit on both seed pairs

[Design at launch](https://github.com/GitMaxer/lane1beta/blob/073dc8c4c3a9bdbbf97e35f4cefbe7c2507c463f/reports/research/frontier0334/EXPOSURE.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52512212038)
· [Measured panels](MEASUREMENTS.md)

The lexical criterion passed. With identical final counts the interleaved
owners produced every word on both probes, 36/36. The blocked owners
produced 14/36. The result reversed over time. At 72 presentations each
interleaved owner gave immediate EOS on all 18 probes. Both blocked
owners already spoke the original four words on both probes. None of the
midpoint stops were missing physical events.

| Seed and ledger | Old after 72 /8 | New after 72 /10 | Old after 162 /8 | New after 162 /10 | End total /18 |
|---|---|---|---|---|---|
| [1897 blocked](decisions-1897-blocked.csv) | 8 | 0 | 2 | 4 | 6 |
| [1897 interleaved](decisions-1897-interleaved.csv) | 0 | 0 | 8 | 10 | 18 |
| [1898 blocked](decisions-1898-blocked.csv) | 8 | 0 | 2 | 6 | 8 |
| [1898 interleaved](decisions-1898-interleaved.csv) | 0 | 0 | 8 | 10 | 18 |

Both blocked owners lost six of the eight previously correct old probes.
On 1897 the only retained old word was Mark. On 1898 it was black.
The new words spoken correctly were ball and walks in both runs and red
in 1898. On 1897 blocked, eight of the twelve final lexical misses emitted
walks with EOS. See block before, task lexical and output_json. The
withheld and seen prompts for each word moved together. No early snapshot
alone predicts the final ordering.

### Within a single nine-word instance

Each row here pools two separately trained owners under the same schedule.
Each individual owner faced all four families of questions.

| Order | Readout | Original targets /72 | Added targets /56 | Exact /128 | Reciprocal /64 | Immediate EOS /128 |
|---|---|---|---|---|---|---|
| Blocked | Axis | 0 | 16 | 16 | 2 | 48 |
| Blocked | Start | 0 | 16 | 16 | 2 | 44 |
| Interleaved | Axis | 23 | 31 | 54 | 6 | 74 |
| Interleaved | Start | 28 | 35 | 63 | 10 | 65 |

After interleaving, start gained 12 previously stopped answers and lost
three previously correct ones. Nine gains and no losses came from 1897.
On 1898 three gains and three losses canceled. In both interleaved owners
every start miss had the target uniquely second behind EOS. Although
both passed every lexical control, neither completed all four requests
in a scene. The blocked owners stopped less often overall while giving
more incorrect words. Counting utterances alone would reverse the ranking.

All 728 responses ended in a learned EOS without missing events or extra
recovery windows. The eight repeat checks reproduced the same captures.
There were 648 presentations, 6,480 training ticks, 1,152 Mesh updates
and 1,296 dendritic updates across the four runs. Source fields are
train.mesh, train.dendritic, train.ticks, response.finish and
response.steps[].recovery. Final lexical rechecks were identical.
The data support interleaving for these two seed pairs and the fixed
curriculum. They cannot establish a capacity limit, population effect
or a unique causal role for recency versus spacing. The next extension
uses the interleaved order and tests a new vocabulary composition.
