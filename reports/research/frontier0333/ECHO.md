# Exploratory ablation · Does the source cue dominate the answer?

This follow-up was designed after observing the main 1887 small-phase
run. The reverse queries elicited the color in all eight cases, despite
correct isolated lexical speech. The main protocol, trials, criteria and
results are unchanged. This study cannot rescue a failed admission.

Repeat the four small-phase owners from scratch with the same order of
setup, training and lexical checks. Use 16 questions about John and Mark
wearing black and white. Assess exact output plus EOS, reciprocal pairs,
cue copies (first emitted token equals the addressed source word), first
event availability, post-generation pair gap and losses. Keep the original
CA3 and preparation activity identical for each paired prompt. Contrast

- dual, the original bounded bidirectional arm,
- mute, identical except for omission of the projected question term,
- axis, only the normalized whole-clause main effect of the opposite role,
  projected to the original query norm without the baseline or question,
- anti, the negative of that axis at the same norm.

The latter two deliberately replace the entire late query. They are stronger
than the bounded update. They cannot establish that the biological pathway
would produce these axes autonomously. The early query history and CA3
selection remain present. An unsupported or ambiguous input keeps the
original fallback. No target, answer mask, logit lookup or teacher enters
the hook. Check exact paired repeats and restoration. Compare within each
new run. Cross-run agreement on the common dual arm is reported separately.

## Measured effects

[Design at launch](https://github.com/GitMaxer/lane1beta/blob/ad99b6a9e691f9eb1667c720e3ea7fe46b553ccf/reports/research/frontier0333/ECHO.md)
· [Native run](https://github.com/GitMaxer/lane1beta/actions/runs/52495507224)
· [Free outputs and decisions](echo.csv) · [Methods](METHODS.md)

All four newly trained instances passed both lexical checks on all four
words (32/32). Every intervention had the correct role and row on all
64 questions. All 256 relational trials produced first events and no
missing decisions. Columns for cue copies give the two directions.
The gap is the post-generation preference for the target over the other
possible answer. Gains and losses compare the same prompt with dual.

| Arm | Forward /32 | Reverse /32 | Exact /64 | Reciprocal /32 | Cue copies F/R | Positive gap /64 | Gains / losses |
|---|---|---|---|---|---|---|---|
| Dual | 14 | 2 | 16 | 0 | 15 / 26 | 37 | — |
| Mute | 13 | 4 | 17 | 0 | 15 / 21 | 38 | 4 / 3 |
| Axis | 32 | 32 | **64** | **32** | 0 / 0 | 64 | 48 / 0 |
| Anti | 0 | 0 | **0** | **0** | 0 / 0 | 0 | 0 / 16 |

| Seed | Dual /16 | Mute /16 | Axis /16 | Anti /16 | Median cosine distance, dual / mute / axis / anti |
|---|---|---|---|---|---|
| 1885 | 4 | 4 | 16 | 0 | .0392 / .0109 / 1.0740 / .9260 |
| 1886 | 4 | 4 | 16 | 0 | .0368 / .0096 / 1.0619 / .9381 |
| 1887 | 5 | 5 | 16 | 0 | .0330 / .0095 / 1.0000 / 1.0000 |
| 1888 | 3 | 4 | 16 | 0 | .0346 / .0076 / 1.0878 / .9122 |

The negative axis produced the opposite word with EOS in **64/64**.
Muting only the projected question reduced first-token copying by five
without recovering any reciprocal pairs. It left the original native
query and earlier activity intact. Replacing the whole late query made
a much larger rotation. These interventions isolate a sufficient signal
in this setting. They do not measure a minimal dose or independently
identify the contributions of baseline removal and stronger contrast.

### A single reverse query

Seed 1887, wear.0.0.right.0. “John wears black and Mark wears white.
Who wears black?” John is the target and Mark the foil. The rank and
margin use 50,257 tokens. Every output below includes the initial space.

| Arm | Free output, JSON string | Rank of John | John minus Mark |
|---|---|---|---|
| Dual | `" black<\u007cendoftext\u007c>"` | 2 | +1.049 |
| Mute | `" black<\u007cendoftext\u007c>"` | 2 | +0.872 |
| Axis | `" John<\u007cendoftext\u007c>"` | 1 | +3.301 |
| Anti | `" Mark<\u007cendoftext\u007c>"` | 4 | −3.304 |

John already beat Mark under dual. Black beat John by 1.868. A two-name
answer mask would have hidden this error. The free generation used no
such mask. See echo.csv, phase small-1887, columns output_json, rank,
margin, gap, role, row and ca3_json.

### Repeating the common arm

Retraining from a seed did not reproduce a byte-identical exported
owner on any of the four runners. Restoration **within** each run passed.
The figures below compare dual across the primary small phase and this
new training run. Physical agreement additionally requires ticks, frames,
event availability and CA3 indices. All 16 paired first events were
available for every seed.

| Seed | Same output IDs /16 | Physical agreement /16 | Same feature hash /16 | Max absolute change in gap | Max absolute change in full margin |
|---|---|---|---|---|---|
| 1885 | 16 | 16 | 16 | 0 | 0 |
| 1886 | 16 | 16 | 0 | 2.043e−7 | 1.907e−6 |
| 1887 | 16 | 16 | 0 | 9.808e−5 | 1.545e−4 |
| 1888 | 13 | 6 | 0 | .10168 | .09383 |

On 1888 the original small phase had no first event for either name on
either lexical probe. Both names passed both probes in the new run.
Three decision sequences and nine tick counts changed in the common
arm. The original 4/16 became 3/16. This is a material reproducibility
limit. We cannot attribute the difference to one implementation detail
from these logs. The paired contrasts above use only the rerun.
Source fields are primary block.owner, ablation end.owner, case.rank,
case.gap and the observation fields listed in [Methods](METHODS.md).
