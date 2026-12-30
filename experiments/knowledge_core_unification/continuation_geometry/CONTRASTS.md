# Second-decision localization

Matched starts require the expected first ID in both runs and two real second events. Pairs compare different ordinary and double prompts. Same input concerns the phase query before the contextual mixture. Same feature concerns the full physical decoder input hash. Correct flip means stop on single and emit the requested word on double. Both exact also requires subsequent EOS. The last column lower-bounds unavoidable mistakes for any deterministic decoder of the observed features alone, grouped within each fixed owner. Missing events are excluded here and retained in the source accuracy denominators.

| Panel | Mode | Arm | N | Matched | Same input | Same feature | Same winner | Both EOS | Correct flip | Both exact | Min errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | reference | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| primary | reference | bound | 54 | 54 | 0 | 0 | 53 | 53 | 0 | 0 | 0 |
| primary | credit | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| primary | credit | bound | 54 | 54 | 0 | 0 | 40 | 40 | 5 | 5 | 0 |
| primary | focus | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| primary | focus | bound | 54 | 54 | 0 | 0 | 0 | 0 | 54 | 54 | 0 |
| primary | combined | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| primary | combined | bound | 54 | 54 | 0 | 0 | 0 | 0 | 54 | 54 | 0 |
| primary | recovery | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| primary | recovery | bound | 54 | 54 | 0 | 0 | 0 | 0 | 54 | 54 | 0 |
| independent | reference | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| independent | reference | bound | 54 | 50 | 0 | 0 | 49 | 49 | 0 | 0 | 0 |
| independent | combined | stock | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| independent | combined | bound | 54 | 54 | 0 | 0 | 0 | 0 | 54 | 54 | 0 |

## Change only the second query

Each double prompt and first physical read are identical within the pair. Compare bound against a neutral query or a one-coordinate rotation. Prefix gains and losses require the first two IDs. Full gains and losses include final EOS. Counts retain missing events as failures. Hash and margin comparisons require two second events. Delta is the median paired difference in target minus EOS score, bound less control.

| Panel | Mode | Control | N | Start | Matched | Input Δ | Feature Δ | Winner Δ | Prefix + | Prefix − | Full + | Full − | Delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | reference | quiet | 54 | 54 | 54 | 54 | 54 | 1 | 0 | 0 | 0 | 0 | 2.4739 |
| primary | reference | roll | 54 | 54 | 54 | 54 | 54 | 0 | 0 | 0 | 0 | 0 | 0.9073 |
| primary | credit | quiet | 54 | 54 | 54 | 54 | 54 | 14 | 5 | 0 | 5 | 0 | 2.3805 |
| primary | credit | roll | 54 | 54 | 54 | 54 | 54 | 10 | 5 | 0 | 5 | 0 | 0.8724 |
| primary | focus | quiet | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 11.7502 |
| primary | focus | roll | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 4.9824 |
| primary | combined | quiet | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 11.3135 |
| primary | combined | roll | 54 | 54 | 54 | 54 | 54 | 53 | 53 | 0 | 53 | 0 | 4.9913 |
| primary | recovery | quiet | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 11.5803 |
| primary | recovery | roll | 54 | 54 | 54 | 54 | 54 | 53 | 53 | 0 | 53 | 0 | 5.3807 |
| independent | reference | quiet | 54 | 50 | 50 | 50 | 50 | 1 | 0 | 0 | 0 | 0 | 2.8233 |
| independent | reference | roll | 54 | 50 | 50 | 50 | 50 | 4 | 0 | 0 | 0 | 0 | 0.8552 |
| independent | combined | quiet | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 11.5284 |
| independent | combined | roll | 54 | 54 | 54 | 54 | 54 | 54 | 54 | 0 | 54 | 0 | 4.2594 |
