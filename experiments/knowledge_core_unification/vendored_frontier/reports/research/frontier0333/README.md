# Frontier 03.3.3 · Bidirectional relational retrieval

**The bounded adapter failed the primary decision. No installation.**
It located all 320 addresses. None of the 160 reciprocal pairs passed.
A stronger readout solved the first four-word ablation. Its performance
on the new cohorts is reported separately.

[Findings and decision](RESULTS.md) · [Native measurements](MEASUREMENTS.md)
· [Methods](METHODS.md) · [Exploratory ablation](ECHO.md)
· [Independent cohorts](TRANSFER.md)
· [Design at launch](https://github.com/GitMaxer/lane1beta/blob/7d69d39470c02720344fa98f467385477c791514/reports/research/frontier0333/README.md)

## Fixed design

Research only, stacked on 03.3.2 at 93ccadfe903f1bf99b792bf1677308566637dc9f.
Use fresh native Flat 4×256 coincidence owners, seeds 1885 through 1888,
one isolated CPU runner per seed, one thread, 3.5 GiB and 3900 s guards.
No GPU, private data, master, installation or production changes. Keep
the pinned native runtime, original 03.1 free-route capture, greedy output,
recovery, 50,257 ordered competitors, owner checks and EOS requirement.

### Two sequential curricula

Only lexical repetition is taught. Each word has two isolated training
templates and one withheld repetition question. No tested scene or question
is taught. The training schedule is fixed before measurements.

| Phase | Words | Presentations | Evaluation |
|---|---|---|---|
| small | John, Mark, black, white | 72 over three waves | who wears which color |
| expanded | same four plus red, book, ball, runs, walks | 108 over three more waves | original plus object/color, agent/action and agent/object |

Both phases use the same owner without a reset. All nine words receive
12 presentations in phase two, including the first four, so changes after
expansion also reflect rehearsal and additional training. Phase two is not
a pure intervention on vocabulary size. Test one seen and one withheld
lexical prompt for each active word before and after the relational panel.
Qualification in each phase requires both prompts correct for every word.
Post-panel controls with the adapter inactive must be identical. Include
every owner even on failure. Report strata where both possible spoken
outputs in a direction meet the lexical prerequisite.

### Interventions

A controlled parallel-clause scaffold supplies two varying slots. Encode
all four spans and match question words to either role by native cosine
(floor .80, gap above .05). Require a unique role and row. No template
selects direction or identifies the requested answer class. Two observed
and two hypothetical whole clauses form a local 2×2 table. Read the main
effect of the opposite role at the addressed row. No singleton embedding
is delivered as the answer. Preserve the 03.3.2 projected event budget,
query norm, gain .25 and the original question component. Intervention
is after CA3 preparation. Check paired upstream invariants, delivered
query, unchanged clock, vocabulary, repeats and rollback.

Run stock, question-only, dual and sign-flipped dual on identical prompts.
Forward dual and reverse question-only correspond to the earlier mechanism
when the role match is unique. Verify algebraic parity on the fixed panel
with pure tests. Do not compare absolute scores across different training
schedules. No logit, target, teacher, foil or task flag is available to the
adapter. An unsupported frame falls back to stock. Missing, ambiguous or
multiple addresses with a supported frame fall back to the question cue.

### Endpoints and admission

For each family use two assignments × two clause orders × two cue roles
× two foci. Each assertion is tested in both directions. Count a reciprocal
pair only if both independent native answers are exact with EOS and no
absent decision. There are 8 pairs in small and 32 in expanded per arm
and owner. Also count complete four-question scenes, separate direction
scores, first events, lost and gained answers, lexical retention across
the two phases and original-family change. Reverse prompts are fixed in
advance, without feeding one generated answer back as a cue.

Advancement requires at least two owners qualified in both phases. Each
such owner must have complete first events, more reciprocal pairs than
each control in both phases, no losses vs stock or question-only, at
least one complete scene per family, no loss on previously correct small
cases after expansion and safe negative controls. Six unscored negative
prompts per owner cover duplicate values, duplicate keys, missing cues,
multiple rows, cross-role cues and unsupported text. Require no event
selection and exact fallback parity. Record both unscored free outputs.
An inactive intervention cannot force the native speaker to abstain.

As secondary diagnostics report (1) target minus other plausible word
using the observed physical read and the actual projector AFTER generation,
(2) full-vocabulary rank and margin, (3) paired decoder query, Mesh input,
L5 and physical read distances under reordering, exchange and reversal,
(4) proximity to each held-out lexical response. Keep missingness explicit.
Positive pairwise gaps and correct addressing are insufficient for a hit.
Derived comparisons share prompts and owners. No installation authority.

Native workflow frontier0333-native.yml. Receipts in each artifact's
geometry.log use the FRONTIER0333 prefix. No latent vectors exported.
