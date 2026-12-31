# P43 — faster training does not automatically improve semantic learning
Six actual six-wave A144 owners: five train4 (2963/2971 stock/dose
and prospective seed3011 stock), one prospective train20 control
(3011 stock). 14,348 physical ticks, 1,681 scored native SLL
updates, 564 free calls, 4 focused component tests PASS.
All original prior source order/actual teacher targets, pristine
and initial native held receipts match; actual 48 positions,
192 decoder ticks and 240 full training ticks per wave. Context
mode, no fact-trace payload supplied to decoder. Native 4 ms
attack scoped to each actual training/read window. Training and
evaluation no extra dwell; read owner restored exactly.

| Seed/credit | Prior train20/read20 A6 | Prior train20/read4 A6 | Train4/read20 A6 | Train4/read4 A6 |
|---|---:|---:|---:|---:|
| 2963 dose | 0/16 | 8/16 | 0/16 | 8/16 |
| 2971 dose | 6/16 | 8/16 | 7/16 | 7/16 |
| 2963 stock | 4/16 | 8/16 | 0/16 | 6/16 |
| 2971 stock | 8/16 | 8/16 | 8/16 | 8/16 |
| 3011 stock (new initialization) | 3/16 | 8/16 | 0/16 | 8/16 |
| Totals | 21/80 | 40/80 | 15/80 | 37/80 |

Matched 5 train4 arms had 1,411 scored positions of 1,440
possible vs 1,317 for corresponding train20 arms (+94 scored,
equal total physical training budget). More scored credit did
not produce better aggregate native language: at the same
80/80 eventful first reads, train4/read4 had 37/80 exact vs
40/80 train20/read4, 78 vs 80 learned EOS, two eventless later
positions vs zero. 4 previously exact responses lost and 1
gained. Both read4 policies cost 800 full-panel ticks.
No pair of opposite same-cue contexts completely correct
(0/40). On prospective 3011, train4/read20 A3=0/16 first
eventful0/16 while read4 gives 7/16 first eventful16/16;
at A6 read4 recovers 8/16. Train20/read4 also yields 8/16.
Thus training/read timing compatibility matters, but training4
is not a universal improvement, even when read4 matches it.

## Earlier acquisitions and unsupported probes
Train4/read4 A3=37/80 exact and A6=37/80, but per-query
transition is 33 retained, 4 lost, 4 gained. Same curriculum
through A144, not proof of continual A→B retention.
Across the five train4 arms, read20 negative probes emit
nonempty output with learned EOS on 10/30. Read4 emits
nonempty output and learned EOS on all 30/30 negative probes.
They are source-defined unknown/ambiguous/conflicting/negated
cases, with no supplied response truth. Nonempty output
does not certify a false fact, and stock silence is not a
verified semantic abstention; nonetheless fast physiology
makes unsupported output more frequent. This is a material
additional release blocker. The candidate must be qualified
with source/evidence-dependent acceleration and explicit
epistemic behavior before default.

## Decision
Retain old native training by default; 4 ms read path remains
a promising conditional optimization, not always-on. Test
mixed source-balanced timing (P44), and distinguish source
authority from merely active address selection when deciding
whether to accelerate a read (P45); no answer injection or
forced EOS. New seed3011 is independent initialization but
same relation source corpus. No production, shared/main or GPU.
See [RESEARCH.md](RESEARCH.md) for primary temporal flexibility
and membrane time-constant research.
