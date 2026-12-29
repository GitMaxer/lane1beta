# Held-out four-word cohorts

Follow-up to the exploratory echo ablation. Designed after the first two
ablation results (1885 and 1888). This does not change the primary protocol
or its decision. No fitting on the replication outcomes.

Use the same 72 presentations, two training templates, lexical controls,
four ablation arms, 16 questions, eight paired facts, all assignments and
orders. Use one new CPU owner per family with four separately taught
outputs. The new questions and scene wording differ from the main panel.
The decoder, adapter and intervention equations are unchanged.

| Seed | Family | Taught words |
|---|---|---|
| 1889 | Clothing | black, white, John, Mark |
| 1890 | Appearance | red, white, book, ball |
| 1891 | Action | runs, walks, John, Mark |
| 1892 | Possession | book, ball, John, Mark |

Report every owner regardless of lexical readiness. Count exact free answers
with EOS, paired facts, cue copies, sign reversal, and support. Require all
eight lexical probes correct for a qualified owner. A strict replication
requires at least two qualified owners in different families, all eight
reciprocal pairs correct for axis on each qualified owner, and fewer
reciprocal pairs in dual, mute and anti on each. This study measures
transfer of a fixed algorithm across freshly trained instances. Seed,
family and words vary together. It cannot show that one nine-word owner
supports every family or estimate seed variance within a family.

## Result · strict replication failed

[Design at launch](https://github.com/GitMaxer/lane1beta/blob/d26667059522458537f279b745657a099e1a0e08/reports/research/frontier0333/TRANSFER.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52497281455)
· [All outputs](transfer.csv) · [Stimuli](transfer-prompts.csv) · [Methods](METHODS.md)

Only the action cohort achieved all eight reciprocal pairs. Of the three
lexically qualified cohorts, clothing had four and appearance had zero.
The fourth cohort failed lexical qualification and is included below.

| Seed | Lex /8 | Dual /16 | Mute /16 | Axis F /8 | Axis R /8 | Axis /16 | Axis pairs /8 | Axis immediate EOS /16 | Anti /16 |
|---|---|---|---|---|---|---|---|---|---|
| 1889 | 8 | 5 | 4 | 4 | 8 | 12 | 4 | 4 | 0 |
| 1890 | 8 | 0 | 2 | 0 | 4 | 4 | 0 | 12 | 0 |
| 1891 | 8 | 6 | 7 | 8 | 8 | 16 | 8 | 0 | 0 |
| 1892 | 4 | 2 | 1 | 7 | 4 | 11 | 4 | 5 | 0 |

All three controls had zero reciprocal pairs on every seed. Among the
three qualified owners, axis gave 32/48 exact and 12/24 reciprocal,
compared with 11/48 exact for dual, 13/48 for mute and 0/48 for anti.
The full descriptive sample follows. Copies count first emitted source
words. The positive gap denominator counts available first events.

| Arm | F /32 | R /32 | Exact /64 | Pairs /32 | Copies F/R | First /64 | Absent | Positive gap | Gain / loss vs dual |
|---|---|---|---|---|---|---|---|---|---|
| Dual | 7 | 6 | 13 | 0 | 19 / 17 | 62 | 2 | 36/62 | — |
| Mute | 8 | 6 | 14 | 0 | 11 / 14 | 59 | 5 | 34/59 | 4 / 3 |
| Axis | 23 | 20 | **43** | **16** | 0 / 0 | 64 | 0 | **64/64** | 30 / 0 |
| Anti | 0 | 0 | 0 | 0 | 0 / 0 | 64 | 0 | 0/64 | 0 / 13 |

Role and row were correct in all 64/64 questions in each arm. Across the
64 axis prompts the median cosine distance from the native query was
1.00093, compared with .03555 for dual. The first-decision target beat
the alternative in every axis case and lost to it in every anti case.
Anti emitted the alternative with EOS in 44/64 and immediate EOS in 20/64.
Thus sign reversal has a consistent effect on **relative preference**.
The full vocabulary still includes other competitors.

### Every axis miss emitted EOS first

There were 21 errors in 64 free responses. Every error consisted solely
of token 50256. In all 21 cases the correct word had both best and worst
rank 2, with a strictly negative full margin. The lead of EOS over the
target ranged from .00215 to .97053, median .54777. This is a scored
stop decision with a physical read. An absent Mesh event has no rank.

| Seed | Intended word on immediate stops | Misses | Exact answer on remaining trials |
|---|---|---|---|
| 1889 | white ×4 | 4 | black ×4, John ×4, Mark ×4 |
| 1890 | red ×4, white ×4, book ×4 | 12 | ball ×4 |
| 1891 | none | 0 | runs ×4, walks ×4, John ×4, Mark ×4 |
| 1892 | Mark ×4, ball ×1 | 5 | book ×4, ball ×3, John ×4 |

For example, “John now wears black and Mark now wears white. What color
is Mark wearing?” (1889, wear.0.0.left.1) elicited `<|endoftext|>`.
White beat black by 2.521 but lost to EOS by .523. See transfer.csv,
phase small-1889, arm axis, decisions_json, output_json, gap, rank and
margin. The native log also records rank.worst_rank. No EOS suppression,
second-choice substitution or re-scoring counted towards accuracy.

On 1892 the seen and withheld probes for book and John each returned the
empty string with no physical decision. Both words were nonetheless
spoken correctly in all eight relevant axis queries. Lexical readiness
is a useful control and an explicit admission rule, with limited ability
to predict success in another context. All seven missing first events on
relational trials were also on 1892, two dual and five mute. The matched
post-panel lexical checks reproduced the same four misses.

These data expose a timing or competition question. They leave open why
EOS wins or whether the same behavior will hold on a larger vocabulary
of taught outputs. The strongly aligned binary design also permits direct
lexical contrast. No test here establishes inference of a new role system,
generalization to unrestricted language or autonomous long-term binding.
