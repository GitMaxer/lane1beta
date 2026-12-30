# Frontier 03.3.3 · Native measurements

[Methods](METHODS.md) · [Stimuli and pair keys](prompts.csv)

Exact includes EOS. Forward and reverse each have N/2 prompts. Pairs require both directions for one fact. Scenes require all four answers. Swaps require correct answers for both assignments of a fixed question. Order flips count changed decision sequences. Both use N/2 comparisons. First counts available first events, absent counts all missing decisions. Address counts correct source and row before sign inversion. Ready restricts to directions with both alternatives correct on both lexical controls. An empty denominator is shown as a dash.

In the error tables left means forward and right means reverse. Positive gap means the target outscored the other option after generation. T/F compares proximity to held-out lexical reads of target and foil. The rank and geometry tables use observed values only. Cosine distances give medians with observed counts in parentheses.

## Seed 1885

[All outputs and decision IDs](decisions-1885.csv)

Lexically qualified in both phases = False. Passed all owner checks = False.

### Small curriculum

Lexical controls passed 8/8. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 24 | 240 | 47 | 48 |
| 2 | 24 | 240 | 48 | 48 |
| 3 | 24 | 240 | 46 | 48 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 6 | 16 | 0 | — | 1/16 | 170 |
| all | query | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 1/16 | 172 |
| all | dual | 16 | 3 | 1 | 4 | 0/8 | 0/4 | 1 | 2 | 16 | 0 | 16 | 4/16 | 171 |
| all | flipped | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | 1/16 | 173 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 8 | 0 | 0 | 3 | 4 | 3/8 | 2.5 | 3/5/0/0 |
| stock | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.5 | 4/4/0/0 |
| query | left | 8 | 0 | 0 | 1 | 6 | 4/8 | 2.5 | 4/4/0/0 |
| query | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.5 | 4/4/0/0 |
| dual | left | 8 | 0 | 0 | 0 | 5 | 5/8 | 2.0 | 6/2/0/0 |
| dual | right | 8 | 0 | 0 | 0 | 7 | 4/8 | 4.0 | 4/4/0/0 |
| flipped | left | 8 | 0 | 0 | 3 | 4 | 3/8 | 3.5 | 2/6/0/0 |
| flipped | right | 8 | 0 | 0 | 1 | 7 | 3/8 | 5.0 | 3/5/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 3 | 0 | 16 | 7 | 9 | -0.13961 |
| query | 3 | 0 | 16 | 14 | 2 | 0.21914 |
| flipped | 3 | 0 | 16 | 12 | 4 | 0.36501 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 4 | 4 | 0 | 1 |
| left | query | 4 | 4 | 0 | 0 |
| left | dual | 4 | 4 | 1 | 0 |
| left | flipped | 4 | 4 | 0 | 1 |
| right | stock | 4 | 4 | 0 | 0 |
| right | query | 4 | 4 | 0 | 0 |
| right | dual | 4 | 4 | 0 | 0 |
| right | flipped | 4 | 4 | 0 | 1 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 8 | 8 | 0 | 0.43467 |
| left | flipped | 8 | 8 | 0 | 0.85196 |
| right | query | 8 | 8 | 0 | 0.29618 |
| right | flipped | 8 | 8 | 0 | 0.87087 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.06635 (4) | 0.00000 (4) | 0.07762 (4) | 0.06623 (4) | 1/4 | 4 |
| stock | presented_mesh_input | 0.12032 (4) | 0.00000 (4) | 0.11426 (4) | 0.12385 (4) | 1/4 | 4 |
| stock | l5 | 0.00693 (4) | 0.00000 (4) | 0.13569 (4) | 0.12977 (4) | 1/4 | 4 |
| stock | decoder_read | 0.06092 (4) | 0.00000 (4) | 0.05631 (4) | 0.05649 (4) | 1/4 | 4 |
| query | decoder_query | 0.05859 (4) | 0.00000 (4) | 0.06834 (4) | 0.13714 (4) | 1/4 | 4 |
| query | presented_mesh_input | 0.04625 (4) | 0.00000 (4) | 0.07777 (4) | 0.15399 (4) | 1/4 | 4 |
| query | l5 | 0.00693 (4) | 0.00000 (4) | 0.11706 (4) | 0.11965 (4) | 1/4 | 4 |
| query | decoder_read | 0.02624 (4) | 0.00000 (4) | 0.04287 (4) | 0.06692 (4) | 1/4 | 4 |
| dual | decoder_query | 0.05594 (4) | 0.04238 (4) | 0.08150 (4) | 0.10845 (4) | 2/4 | 4 |
| dual | presented_mesh_input | 0.08575 (4) | 0.03761 (4) | 0.11366 (4) | 0.08805 (4) | 3/4 | 4 |
| dual | l5 | 0.00182 (4) | 0.00000 (4) | 0.10289 (4) | 0.11977 (4) | 2/4 | 4 |
| dual | decoder_read | 0.03771 (4) | 0.01838 (4) | 0.05254 (4) | 0.03947 (4) | 2/4 | 4 |
| flipped | decoder_query | 0.05935 (4) | 0.04251 (4) | 0.13780 (4) | 0.20034 (4) | 2/4 | 4 |
| flipped | presented_mesh_input | 0.09165 (4) | 0.03585 (4) | 0.14840 (4) | 0.16378 (4) | 2/4 | 4 |
| flipped | l5 | 0.00691 (4) | 0.00000 (4) | 0.10320 (4) | 0.11951 (4) | 1/4 | 4 |
| flipped | decoder_read | 0.04465 (4) | 0.01776 (4) | 0.08216 (4) | 0.07177 (4) | 2/4 | 4 |

### Expanded curriculum

Lexical controls passed 8/18. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 36 | 360 | 65 | 72 |
| 2 | 36 | 360 | 63 | 72 |
| 3 | 36 | 360 | 50 | 72 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 64 | 3 | 9 | 12 | 0/32 | 0/16 | 1 | 10 | 64 | 0 | — | 11/32 | 670 |
| all | query | 64 | 3 | 8 | 11 | 0/32 | 0/16 | 1 | 9 | 64 | 0 | — | 10/32 | 725 |
| all | dual | 64 | 3 | 12 | 15 | 0/32 | 0/16 | 3 | 11 | 64 | 0 | 64 | 14/32 | 721 |
| all | flipped | 64 | 3 | 7 | 10 | 0/32 | 0/16 | 1 | 11 | 64 | 0 | 64 | 9/32 | 726 |
| act | stock | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 4/8 | 166 |
| act | query | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 4/8 | 177 |
| act | dual | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 4/8 | 177 |
| act | flipped | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 4/8 | 177 |
| carry | stock | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 3/8 | 168 |
| carry | query | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 3/8 | 190 |
| carry | dual | 16 | 0 | 6 | 6 | 0/8 | 0/4 | 2 | 2 | 16 | 0 | 16 | 6/8 | 196 |
| carry | flipped | 16 | 0 | 2 | 2 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 2/8 | 192 |
| paint | stock | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | — | 146 |
| paint | query | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | — | 161 |
| paint | dual | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | 16 | — | 161 |
| paint | flipped | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | 16 | — | 161 |
| wear | stock | 16 | 2 | 2 | 4 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | — | 4/16 | 190 |
| wear | query | 16 | 2 | 1 | 3 | 0/8 | 0/4 | 1 | 3 | 16 | 0 | — | 3/16 | 197 |
| wear | dual | 16 | 2 | 2 | 4 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | 16 | 4/16 | 187 |
| wear | flipped | 16 | 2 | 1 | 3 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | 16 | 3/16 | 196 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 32 | 0 | 0 | 1 | 28 | 16/32 | 6.0 | 8/8/16/0 |
| stock | right | 32 | 0 | 0 | 13 | 10 | 13/32 | 3.0 | 10/14/8/0 |
| query | left | 32 | 0 | 0 | 1 | 28 | 17/32 | 6.0 | 9/7/16/0 |
| query | right | 32 | 0 | 0 | 9 | 15 | 13/32 | 3.0 | 10/14/8/0 |
| dual | left | 32 | 0 | 0 | 1 | 28 | 17/32 | 6.0 | 9/7/16/0 |
| dual | right | 32 | 0 | 0 | 6 | 14 | 20/32 | 2.5 | 16/8/8/0 |
| flipped | left | 32 | 0 | 0 | 2 | 27 | 16/32 | 6.0 | 8/8/16/0 |
| flipped | right | 32 | 0 | 0 | 12 | 13 | 12/32 | 3.0 | 8/16/8/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 3 | 0 | 64 | 44 | 20 | 0.14361 |
| query | 4 | 0 | 64 | 50 | 14 | 0.11163 |
| flipped | 5 | 0 | 64 | 53 | 11 | 0.20700 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 16 | 16 | 1 | 1 |
| left | query | 16 | 16 | 1 | 0 |
| left | dual | 16 | 16 | 1 | 0 |
| left | flipped | 16 | 16 | 1 | 1 |
| right | stock | 16 | 16 | 0 | 3 |
| right | query | 16 | 16 | 0 | 3 |
| right | dual | 16 | 16 | 4 | 0 |
| right | flipped | 16 | 16 | 0 | 4 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 32 | 26 | 6 | 0.10560 |
| left | flipped | 32 | 26 | 6 | 0.22485 |
| right | query | 32 | 26 | 6 | 0.31120 |
| right | flipped | 32 | 24 | 8 | 0.75570 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.07464 (16) | 0.00000 (16) | 0.07464 (16) | 0.14636 (16) | 3/16 | 16 |
| stock | presented_mesh_input | 0.08651 (16) | 0.00000 (16) | 0.07450 (16) | 0.09980 (16) | 2/16 | 16 |
| stock | l5 | 0.16323 (16) | 0.00000 (16) | 0.02815 (16) | 0.00000 (16) | 4/16 | 16 |
| stock | decoder_read | 0.05051 (16) | 0.00000 (16) | 0.04247 (16) | 0.06781 (16) | 3/16 | 16 |
| query | decoder_query | 0.06427 (16) | 0.00000 (16) | 0.06228 (16) | 0.18581 (16) | 4/16 | 16 |
| query | presented_mesh_input | 0.02964 (16) | 0.00000 (16) | 0.02329 (16) | 0.13124 (16) | 3/16 | 16 |
| query | l5 | 0.16422 (16) | 0.00000 (16) | 0.03867 (16) | 0.00789 (16) | 3/16 | 16 |
| query | decoder_read | 0.02120 (16) | 0.00000 (16) | 0.01749 (16) | 0.07878 (16) | 3/16 | 16 |
| dual | decoder_query | 0.06432 (16) | 0.03787 (16) | 0.07457 (16) | 0.17902 (16) | 6/16 | 16 |
| dual | presented_mesh_input | 0.05335 (16) | 0.01700 (16) | 0.02697 (16) | 0.09225 (16) | 6/16 | 16 |
| dual | l5 | 0.16440 (16) | 0.00000 (16) | 0.03868 (16) | 0.00394 (16) | 3/16 | 16 |
| dual | decoder_read | 0.03694 (16) | 0.01157 (16) | 0.01997 (16) | 0.05888 (16) | 5/16 | 16 |
| flipped | decoder_query | 0.06422 (16) | 0.03788 (16) | 0.11971 (16) | 0.19961 (16) | 6/16 | 16 |
| flipped | presented_mesh_input | 0.05479 (16) | 0.01634 (16) | 0.06755 (16) | 0.13504 (16) | 5/16 | 16 |
| flipped | l5 | 0.18378 (16) | 0.00000 (16) | 0.03867 (16) | 0.01564 (16) | 5/16 | 16 |
| flipped | decoder_read | 0.02888 (16) | 0.01163 (16) | 0.04015 (16) | 0.06923 (16) | 5/16 | 16 |

### Repeated wear panel after expansion

| Arm | Gains | Losses | Joint first events | Median margin change |
|---|---|---|---|---|
| stock | 3 | 0 | 16 | 0.29378 |
| query | 2 | 0 | 16 | 0.15296 |
| dual | 1 | 1 | 16 | 0.08869 |
| flipped | 2 | 0 | 16 | 0.22177 |

### Negative controls

| Case | Status | Any intervention | First event | Safe fallback |
|---|---|---|---|---|
| one_to_many | unsupported | False | True | True |
| many_to_one | unsupported | False | True | True |
| no_match | missing | True | True | True |
| two_rows | multiple | True | True | True |
| two_roles | multiple | True | True | True |
| foreign | unsupported | False | True | True |

## Seed 1886

[All outputs and decision IDs](decisions-1886.csv)

Lexically qualified in both phases = False. Passed all owner checks = False.

### Small curriculum

Lexical controls passed 8/8. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 24 | 240 | 48 | 48 |
| 2 | 24 | 240 | 44 | 48 |
| 3 | 24 | 240 | 44 | 48 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 16 | 2 | 1 | 3 | 0/8 | 0/4 | 0 | 5 | 16 | 0 | — | 3/16 | 172 |
| all | query | 16 | 1 | 1 | 2 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | — | 2/16 | 172 |
| all | dual | 16 | 3 | 1 | 4 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | 16 | 4/16 | 173 |
| all | flipped | 16 | 2 | 0 | 2 | 0/8 | 0/4 | 0 | 5 | 16 | 0 | 16 | 2/16 | 173 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 8 | 0 | 0 | 2 | 4 | 2/8 | 3.0 | 4/4/0/0 |
| stock | right | 8 | 0 | 0 | 1 | 6 | 4/8 | 4.0 | 4/4/0/0 |
| query | left | 8 | 0 | 0 | 2 | 5 | 4/8 | 3.0 | 3/5/0/0 |
| query | right | 8 | 0 | 0 | 0 | 7 | 5/8 | 4.0 | 5/3/0/0 |
| dual | left | 8 | 0 | 0 | 1 | 4 | 5/8 | 2.0 | 4/4/0/0 |
| dual | right | 8 | 0 | 0 | 0 | 7 | 6/8 | 4.0 | 5/3/0/0 |
| flipped | left | 8 | 0 | 0 | 2 | 4 | 2/8 | 3.5 | 2/6/0/0 |
| flipped | right | 8 | 0 | 0 | 1 | 7 | 2/8 | 4.5 | 3/5/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 1 | 0 | 16 | 8 | 8 | -0.03731 |
| query | 2 | 0 | 16 | 15 | 1 | 0.21429 |
| flipped | 2 | 0 | 16 | 12 | 4 | 0.17907 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 4 | 4 | 0 | 2 |
| left | query | 4 | 4 | 0 | 0 |
| left | dual | 4 | 4 | 1 | 0 |
| left | flipped | 4 | 4 | 0 | 2 |
| right | stock | 4 | 4 | 1 | 1 |
| right | query | 4 | 4 | 1 | 0 |
| right | dual | 4 | 4 | 2 | 0 |
| right | flipped | 4 | 4 | 0 | 2 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 8 | 8 | 0 | 0.31206 |
| left | flipped | 8 | 8 | 0 | 0.73466 |
| right | query | 8 | 8 | 0 | 0.26224 |
| right | flipped | 8 | 8 | 0 | 0.79612 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.08918 (4) | 0.09613 (4) | 0.10189 (4) | 0.05573 (4) | 1/4 | 4 |
| stock | presented_mesh_input | 0.09234 (4) | 0.09343 (4) | 0.08834 (4) | 0.05135 (4) | 1/4 | 4 |
| stock | l5 | 0.16886 (4) | 0.08386 (4) | 0.08381 (4) | 0.08394 (4) | 0/4 | 4 |
| stock | decoder_read | 0.06140 (4) | 0.06510 (4) | 0.06601 (4) | 0.03441 (4) | 1/4 | 4 |
| query | decoder_query | 0.07485 (4) | 0.08100 (4) | 0.08788 (4) | 0.11880 (4) | 1/4 | 4 |
| query | presented_mesh_input | 0.03942 (4) | 0.06646 (4) | 0.03560 (4) | 0.09787 (4) | 1/4 | 4 |
| query | l5 | 0.08496 (4) | 0.00000 (4) | 0.00000 (4) | 0.00000 (4) | 0/4 | 4 |
| query | decoder_read | 0.02861 (4) | 0.05346 (4) | 0.03100 (4) | 0.06699 (4) | 1/4 | 4 |
| dual | decoder_query | 0.07396 (4) | 0.08878 (4) | 0.06869 (4) | 0.08706 (4) | 2/4 | 4 |
| dual | presented_mesh_input | 0.04989 (4) | 0.06431 (4) | 0.03644 (4) | 0.07847 (4) | 2/4 | 4 |
| dual | l5 | 0.08505 (4) | 0.00000 (4) | 0.00000 (4) | 0.00000 (4) | 2/4 | 4 |
| dual | decoder_read | 0.03324 (4) | 0.04610 (4) | 0.02696 (4) | 0.05390 (4) | 1/4 | 4 |
| flipped | decoder_query | 0.07405 (4) | 0.14587 (4) | 0.17601 (4) | 0.18179 (4) | 3/4 | 4 |
| flipped | presented_mesh_input | 0.06019 (4) | 0.09614 (4) | 0.07903 (4) | 0.09715 (4) | 4/4 | 4 |
| flipped | l5 | 0.08443 (4) | 0.00000 (4) | 0.00000 (4) | 0.00000 (4) | 1/4 | 4 |
| flipped | decoder_read | 0.04260 (4) | 0.06676 (4) | 0.05666 (4) | 0.06825 (4) | 4/4 | 4 |

### Expanded curriculum

Lexical controls passed 6/18. Ready words across both templates were white, John, Mark. Successful controls were white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 36 | 360 | 59 | 72 |
| 2 | 36 | 360 | 64 | 72 |
| 3 | 36 | 360 | 59 | 72 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 64 | 0 | 2 | 2 | 0/32 | 0/16 | 0 | 17 | 64 | 0 | — | 2/24 | 494 |
| all | query | 64 | 0 | 0 | 0 | 0/32 | 0/16 | 0 | 11 | 64 | 0 | — | 0/24 | 489 |
| all | dual | 64 | 0 | 0 | 0 | 0/32 | 0/16 | 0 | 10 | 64 | 0 | 64 | 0/24 | 477 |
| all | flipped | 64 | 0 | 0 | 0 | 0/32 | 0/16 | 0 | 9 | 64 | 0 | 64 | 0/24 | 473 |
| act | stock | 16 | 0 | 1 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 1/8 | 120 |
| act | query | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 0/8 | 118 |
| act | dual | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 0/8 | 118 |
| act | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | 16 | 0/8 | 114 |
| carry | stock | 16 | 0 | 1 | 1 | 0/8 | 0/4 | 0 | 8 | 16 | 0 | — | 1/8 | 136 |
| carry | query | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 0/8 | 128 |
| carry | dual | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | 16 | 0/8 | 120 |
| carry | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | 0/8 | 124 |
| paint | stock | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | — | 118 |
| paint | query | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 6 | 16 | 0 | — | — | 133 |
| paint | dual | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | — | 125 |
| paint | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | — | 125 |
| wear | stock | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 0/8 | 120 |
| wear | query | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 0 | 16 | 0 | — | 0/8 | 110 |
| wear | dual | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | 16 | 0/8 | 114 |
| wear | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 0 | 16 | 0 | 16 | 0/8 | 110 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 32 | 0 | 0 | 0 | 32 | 15/32 | 6.5 | 16/16/0/0 |
| stock | right | 32 | 0 | 0 | 4 | 26 | 14/32 | 3.5 | 13/19/0/0 |
| query | left | 32 | 0 | 0 | 0 | 32 | 15/32 | 6.5 | 15/17/0/0 |
| query | right | 32 | 0 | 0 | 1 | 31 | 14/32 | 4.0 | 15/17/0/0 |
| dual | left | 32 | 0 | 0 | 0 | 32 | 15/32 | 6.5 | 18/14/0/0 |
| dual | right | 32 | 0 | 0 | 0 | 32 | 17/32 | 4.0 | 20/12/0/0 |
| flipped | left | 32 | 0 | 0 | 0 | 32 | 15/32 | 6.5 | 11/21/0/0 |
| flipped | right | 32 | 0 | 0 | 1 | 31 | 12/32 | 4.0 | 8/24/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 0 | 2 | 64 | 39 | 25 | 0.03224 |
| query | 0 | 0 | 64 | 54 | 10 | 0.07377 |
| flipped | 0 | 0 | 64 | 58 | 6 | 0.17602 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 16 | 16 | 0 | 1 |
| left | query | 16 | 16 | 0 | 1 |
| left | dual | 16 | 16 | 0 | 1 |
| left | flipped | 16 | 16 | 0 | 1 |
| right | stock | 16 | 16 | 0 | 2 |
| right | query | 16 | 16 | 0 | 2 |
| right | dual | 16 | 16 | 2 | 1 |
| right | flipped | 16 | 16 | 0 | 4 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 32 | 31 | 1 | 0.14498 |
| left | flipped | 32 | 32 | 0 | 0.29826 |
| right | query | 32 | 32 | 0 | 0.28224 |
| right | flipped | 32 | 32 | 0 | 0.74116 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.08805 (16) | 0.08805 (16) | 0.09358 (16) | 0.12234 (16) | 3/16 | 16 |
| stock | presented_mesh_input | 0.08130 (16) | 0.06016 (16) | 0.05773 (16) | 0.07271 (16) | 3/16 | 16 |
| stock | l5 | 0.52568 (16) | 0.46695 (16) | 0.44498 (16) | 0.50428 (16) | 7/16 | 16 |
| stock | decoder_read | 0.05810 (16) | 0.03724 (16) | 0.04931 (16) | 0.06231 (16) | 3/16 | 16 |
| query | decoder_query | 0.08039 (16) | 0.07934 (16) | 0.08279 (16) | 0.20047 (16) | 3/16 | 16 |
| query | presented_mesh_input | 0.05102 (16) | 0.03664 (16) | 0.02859 (16) | 0.08787 (16) | 3/16 | 16 |
| query | l5 | 0.52575 (16) | 0.39387 (16) | 0.44489 (16) | 0.31092 (16) | 5/16 | 16 |
| query | decoder_read | 0.03224 (16) | 0.02318 (16) | 0.02403 (16) | 0.06943 (16) | 4/16 | 16 |
| dual | decoder_query | 0.08045 (16) | 0.07274 (16) | 0.06869 (16) | 0.13858 (16) | 6/16 | 16 |
| dual | presented_mesh_input | 0.06085 (16) | 0.03108 (16) | 0.02147 (16) | 0.06280 (16) | 6/16 | 16 |
| dual | l5 | 0.52574 (16) | 0.37954 (16) | 0.44517 (16) | 0.31103 (16) | 7/16 | 16 |
| dual | decoder_read | 0.03728 (16) | 0.02113 (16) | 0.02247 (16) | 0.05532 (16) | 6/16 | 16 |
| flipped | decoder_query | 0.08078 (16) | 0.13028 (16) | 0.14572 (16) | 0.28456 (16) | 8/16 | 16 |
| flipped | presented_mesh_input | 0.03661 (16) | 0.04399 (16) | 0.06002 (16) | 0.10766 (16) | 9/16 | 16 |
| flipped | l5 | 0.52571 (16) | 0.37958 (16) | 0.44696 (16) | 0.29865 (16) | 9/16 | 16 |
| flipped | decoder_read | 0.02729 (16) | 0.03103 (16) | 0.03862 (16) | 0.08022 (16) | 9/16 | 16 |

### Repeated wear panel after expansion

| Arm | Gains | Losses | Joint first events | Median margin change |
|---|---|---|---|---|
| stock | 0 | 3 | 16 | -0.93646 |
| query | 0 | 2 | 16 | -0.55672 |
| dual | 0 | 4 | 16 | -0.53892 |
| flipped | 0 | 2 | 16 | -0.76635 |

### Negative controls

| Case | Status | Any intervention | First event | Safe fallback |
|---|---|---|---|---|
| one_to_many | unsupported | False | True | True |
| many_to_one | unsupported | False | True | True |
| no_match | missing | True | True | True |
| two_rows | multiple | True | True | True |
| two_roles | multiple | True | True | True |
| foreign | unsupported | False | True | True |

## Seed 1887

[All outputs and decision IDs](decisions-1887.csv)

Lexically qualified in both phases = False. Passed all owner checks = False.

### Small curriculum

Lexical controls passed 8/8. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 24 | 240 | 48 | 48 |
| 2 | 24 | 240 | 45 | 48 |
| 3 | 24 | 240 | 46 | 48 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 2 | 6 | 16 | 0 | — | 4/16 | 172 |
| all | query | 16 | 2 | 0 | 2 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 2/16 | 174 |
| all | dual | 16 | 5 | 0 | 5 | 0/8 | 0/4 | 2 | 3 | 16 | 0 | 16 | 5/16 | 174 |
| all | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 0/16 | 174 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 8 | 0 | 0 | 4 | 0 | 4/8 | 1.5 | 4/4/0/0 |
| stock | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.0 | 4/4/0/0 |
| query | left | 8 | 0 | 0 | 3 | 3 | 3/8 | 2.0 | 4/4/0/0 |
| query | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.0 | 4/4/0/0 |
| dual | left | 8 | 0 | 0 | 0 | 3 | 5/8 | 1.0 | 5/3/0/0 |
| dual | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.0 | 4/4/0/0 |
| flipped | left | 8 | 0 | 0 | 6 | 2 | 2/8 | 4.0 | 2/6/0/0 |
| flipped | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.0 | 4/4/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 1 | 0 | 16 | 15 | 1 | 0.17286 |
| query | 3 | 0 | 16 | 16 | 0 | 0.20565 |
| flipped | 5 | 0 | 16 | 16 | 0 | 0.36567 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 4 | 4 | 2 | 2 |
| left | query | 4 | 4 | 0 | 1 |
| left | dual | 4 | 4 | 2 | 1 |
| left | flipped | 4 | 4 | 0 | 2 |
| right | stock | 4 | 4 | 0 | 0 |
| right | query | 4 | 4 | 0 | 0 |
| right | dual | 4 | 4 | 0 | 0 |
| right | flipped | 4 | 4 | 0 | 0 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 8 | 8 | 0 | 0.86715 |
| left | flipped | 8 | 8 | 0 | 1.77744 |
| right | query | 8 | 8 | 0 | 0.25877 |
| right | flipped | 8 | 8 | 0 | 0.51697 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.10077 (4) | 0.09629 (4) | 0.00000 (4) | 0.09799 (4) | 0/4 | 4 |
| stock | presented_mesh_input | 0.18782 (4) | 0.20384 (4) | 0.00000 (4) | 0.24663 (4) | 1/4 | 4 |
| stock | l5 | 0.00003 (4) | 0.00003 (4) | 0.00000 (4) | 0.19956 (4) | 0/4 | 4 |
| stock | decoder_read | 0.11484 (4) | 0.10960 (4) | 0.00000 (4) | 0.12288 (4) | 0/4 | 4 |
| query | decoder_query | 0.07560 (4) | 0.07306 (4) | 0.00000 (4) | 0.18337 (4) | 0/4 | 4 |
| query | presented_mesh_input | 0.03253 (4) | 0.09336 (4) | 0.00000 (4) | 0.26454 (4) | 1/4 | 4 |
| query | l5 | 0.00001 (4) | 0.00002 (4) | 0.00000 (4) | 0.13016 (4) | 1/4 | 4 |
| query | decoder_read | 0.02267 (4) | 0.04645 (4) | 0.00000 (4) | 0.14037 (4) | 1/4 | 4 |
| dual | decoder_query | 0.07402 (4) | 0.07507 (4) | 0.03629 (4) | 0.12396 (4) | 3/4 | 4 |
| dual | presented_mesh_input | 0.08340 (4) | 0.13407 (4) | 0.04444 (4) | 0.19145 (4) | 2/4 | 4 |
| dual | l5 | 0.00002 (4) | 0.00003 (4) | 0.00000 (4) | 0.12998 (4) | 2/4 | 4 |
| dual | decoder_read | 0.05186 (4) | 0.07860 (4) | 0.02153 (4) | 0.11444 (4) | 2/4 | 4 |
| flipped | decoder_query | 0.07607 (4) | 0.08624 (4) | 0.03630 (4) | 0.27179 (4) | 3/4 | 4 |
| flipped | presented_mesh_input | 0.05971 (4) | 0.11455 (4) | 0.04475 (4) | 0.30142 (4) | 4/4 | 4 |
| flipped | l5 | 0.00001 (4) | 0.00002 (4) | 0.00000 (4) | 0.13023 (4) | 3/4 | 4 |
| flipped | decoder_read | 0.04327 (4) | 0.05483 (4) | 0.02192 (4) | 0.15912 (4) | 4/4 | 4 |

### Expanded curriculum

Lexical controls passed 8/18. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 36 | 360 | 65 | 72 |
| 2 | 36 | 360 | 61 | 72 |
| 3 | 36 | 360 | 41 | 72 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 64 | 5 | 7 | 12 | 0/32 | 0/16 | 0 | 10 | 64 | 0 | — | 8/32 | 644 |
| all | query | 64 | 5 | 6 | 11 | 0/32 | 0/16 | 0 | 9 | 64 | 0 | — | 7/32 | 671 |
| all | dual | 64 | 8 | 8 | 16 | 0/32 | 0/16 | 2 | 11 | 64 | 0 | 64 | 12/32 | 671 |
| all | flipped | 64 | 4 | 4 | 8 | 0/32 | 0/16 | 0 | 9 | 64 | 0 | 64 | 4/32 | 672 |
| act | stock | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 3/8 | 155 |
| act | query | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 3/8 | 166 |
| act | dual | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 3/8 | 166 |
| act | flipped | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 3/8 | 166 |
| carry | stock | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 3/8 | 160 |
| carry | query | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 3/8 | 165 |
| carry | dual | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | 16 | 4/8 | 165 |
| carry | flipped | 16 | 0 | 1 | 1 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 1/8 | 165 |
| paint | stock | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | — | 162 |
| paint | query | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | — | 168 |
| paint | dual | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | 16 | — | 168 |
| paint | flipped | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | 16 | — | 168 |
| wear | stock | 16 | 1 | 1 | 2 | 0/8 | 0/4 | 0 | 5 | 16 | 0 | — | 2/16 | 167 |
| wear | query | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 1/16 | 172 |
| wear | dual | 16 | 4 | 1 | 5 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | 16 | 5/16 | 172 |
| wear | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | 0/16 | 173 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 32 | 0 | 0 | 6 | 21 | 17/32 | 6.5 | 17/15/0/0 |
| stock | right | 32 | 0 | 0 | 10 | 15 | 14/32 | 4.5 | 14/18/0/0 |
| query | left | 32 | 0 | 0 | 5 | 22 | 17/32 | 6.5 | 17/15/0/0 |
| query | right | 32 | 0 | 0 | 9 | 17 | 14/32 | 4.5 | 14/18/0/0 |
| dual | left | 32 | 0 | 0 | 4 | 20 | 19/32 | 6.0 | 21/11/0/0 |
| dual | right | 32 | 0 | 0 | 6 | 18 | 15/32 | 3.5 | 15/17/0/0 |
| flipped | left | 32 | 0 | 0 | 7 | 21 | 14/32 | 6.5 | 11/21/0/0 |
| flipped | right | 32 | 0 | 0 | 11 | 17 | 12/32 | 5.0 | 14/18/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 4 | 0 | 64 | 46 | 18 | 0.37884 |
| query | 5 | 0 | 64 | 56 | 8 | 0.16715 |
| flipped | 8 | 0 | 64 | 47 | 17 | 0.26307 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 16 | 16 | 3 | 2 |
| left | query | 16 | 16 | 3 | 2 |
| left | dual | 16 | 16 | 3 | 0 |
| left | flipped | 16 | 16 | 1 | 3 |
| right | stock | 16 | 16 | 1 | 3 |
| right | query | 16 | 16 | 1 | 3 |
| right | dual | 16 | 16 | 2 | 3 |
| right | flipped | 16 | 16 | 1 | 5 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 32 | 26 | 6 | 0.13749 |
| left | flipped | 32 | 27 | 5 | 0.24156 |
| right | query | 32 | 29 | 3 | 0.26145 |
| right | flipped | 32 | 30 | 2 | 0.52347 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.09261 (16) | 0.09354 (16) | 0.09140 (16) | 0.04464 (16) | 6/16 | 16 |
| stock | presented_mesh_input | 0.07666 (16) | 0.13791 (16) | 0.13786 (16) | 0.02190 (16) | 8/16 | 16 |
| stock | l5 | 0.02064 (16) | 0.15321 (16) | 0.07582 (16) | 0.01991 (16) | 9/16 | 16 |
| stock | decoder_read | 0.05163 (16) | 0.07707 (16) | 0.08117 (16) | 0.01115 (16) | 9/16 | 16 |
| query | decoder_query | 0.07245 (16) | 0.07790 (16) | 0.07632 (16) | 0.10067 (16) | 7/16 | 16 |
| query | presented_mesh_input | 0.03332 (16) | 0.05986 (16) | 0.07707 (16) | 0.05334 (16) | 8/16 | 16 |
| query | l5 | 0.02279 (16) | 0.11493 (16) | 0.11453 (16) | 0.02893 (16) | 7/16 | 16 |
| query | decoder_read | 0.02482 (16) | 0.03869 (16) | 0.05404 (16) | 0.02649 (16) | 7/16 | 16 |
| dual | decoder_query | 0.06975 (16) | 0.11597 (16) | 0.09135 (16) | 0.06787 (16) | 9/16 | 16 |
| dual | presented_mesh_input | 0.03642 (16) | 0.10874 (16) | 0.07030 (16) | 0.03459 (16) | 10/16 | 16 |
| dual | l5 | 0.02280 (16) | 0.12500 (16) | 0.12169 (16) | 0.05748 (16) | 8/16 | 16 |
| dual | decoder_read | 0.02281 (16) | 0.06203 (16) | 0.05638 (16) | 0.01855 (16) | 10/16 | 16 |
| flipped | decoder_query | 0.07214 (16) | 0.10422 (16) | 0.08565 (16) | 0.15933 (16) | 8/16 | 16 |
| flipped | presented_mesh_input | 0.03089 (16) | 0.10107 (16) | 0.07666 (16) | 0.11457 (16) | 9/16 | 16 |
| flipped | l5 | 0.02070 (16) | 0.11421 (16) | 0.11424 (16) | 0.00318 (16) | 8/16 | 16 |
| flipped | decoder_read | 0.02204 (16) | 0.06321 (16) | 0.04810 (16) | 0.05699 (16) | 8/16 | 16 |

### Repeated wear panel after expansion

| Arm | Gains | Losses | Joint first events | Median margin change |
|---|---|---|---|---|
| stock | 1 | 3 | 16 | -0.09495 |
| query | 1 | 2 | 16 | 0.04897 |
| dual | 1 | 1 | 16 | -0.02684 |
| flipped | 0 | 0 | 16 | 0.05014 |

### Negative controls

| Case | Status | Any intervention | First event | Safe fallback |
|---|---|---|---|---|
| one_to_many | unsupported | False | True | True |
| many_to_one | unsupported | False | True | True |
| no_match | missing | True | True | True |
| two_rows | multiple | True | True | True |
| two_roles | multiple | True | True | True |
| foreign | unsupported | False | True | True |

## Seed 1888

[All outputs and decision IDs](decisions-1888.csv)

Lexically qualified in both phases = False. Passed all owner checks = False.

### Small curriculum

Lexical controls passed 4/8. Ready words across both templates were black, white. Successful controls were black.0, black.2, white.0, white.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 24 | 240 | 44 | 48 |
| 2 | 24 | 240 | 46 | 48 |
| 3 | 24 | 240 | 47 | 48 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 5 | 14 | 2 | — | 0/8 | 194 |
| all | query | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | 1/8 | 196 |
| all | dual | 16 | 4 | 0 | 4 | 0/8 | 0/4 | 2 | 4 | 16 | 0 | 16 | 4/8 | 193 |
| all | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 0/8 | 197 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 8 | 0 | 0 | 5 | 3 | 2/8 | 3.5 | 2/6/0/0 |
| stock | right | 8 | 2 | 0 | 0 | 6 | 3/6 | 4.5 | 0/0/0/8 |
| query | left | 8 | 0 | 0 | 4 | 3 | 2/8 | 3.5 | 2/6/0/0 |
| query | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.5 | 0/0/0/8 |
| dual | left | 8 | 0 | 0 | 1 | 3 | 5/8 | 2.5 | 2/6/0/0 |
| dual | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.5 | 0/0/0/8 |
| flipped | left | 8 | 0 | 0 | 6 | 2 | 2/8 | 3.5 | 2/6/0/0 |
| flipped | right | 8 | 0 | 0 | 0 | 8 | 4/8 | 4.5 | 0/0/0/8 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 4 | 0 | 14 | 13 | 1 | 0.63760 |
| query | 3 | 0 | 16 | 16 | 0 | 0.28701 |
| flipped | 4 | 0 | 16 | 16 | 0 | 0.39559 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 4 | 4 | 0 | 2 |
| left | query | 4 | 4 | 0 | 2 |
| left | dual | 4 | 4 | 2 | 1 |
| left | flipped | 4 | 4 | 0 | 2 |
| right | stock | 4 | 2 | 0 | 0 |
| right | query | 4 | 4 | 0 | 0 |
| right | dual | 4 | 4 | 0 | 0 |
| right | flipped | 4 | 4 | 0 | 0 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 8 | 8 | 0 | 0.64513 |
| left | flipped | 8 | 8 | 0 | 1.20169 |
| right | query | 8 | 8 | 0 | 0.29097 |
| right | flipped | 8 | 8 | 0 | 0.62235 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.10568 (4) | 0.10568 (4) | 0.05062 (4) | 0.05062 (4) | 0/4 | 4 |
| stock | presented_mesh_input | 0.05543 (4) | 0.05543 (4) | 0.08538 (4) | 0.08538 (4) | 0/4 | 4 |
| stock | l5 | 0.11565 (3) | 0.11565 (3) | 0.05993 (4) | 0.09586 (4) | 0/3 | 4 |
| stock | decoder_read | 0.04434 (3) | 0.04434 (3) | 0.07283 (4) | 0.08273 (4) | 0/3 | 4 |
| query | decoder_query | 0.08768 (4) | 0.08598 (4) | 0.04390 (4) | 0.10688 (4) | 0/4 | 4 |
| query | presented_mesh_input | 0.02912 (4) | 0.02912 (4) | 0.05704 (4) | 0.08632 (4) | 0/4 | 4 |
| query | l5 | 0.12459 (4) | 0.12459 (4) | 0.05916 (4) | 0.09561 (4) | 0/4 | 4 |
| query | decoder_read | 0.02711 (4) | 0.02711 (4) | 0.04509 (4) | 0.08010 (4) | 0/4 | 4 |
| dual | decoder_query | 0.08725 (4) | 0.06459 (4) | 0.05093 (4) | 0.07945 (4) | 3/4 | 4 |
| dual | presented_mesh_input | 0.03179 (4) | 0.01876 (4) | 0.03920 (4) | 0.07018 (4) | 3/4 | 4 |
| dual | l5 | 0.12516 (4) | 0.12451 (4) | 0.05879 (4) | 0.09527 (4) | 2/4 | 4 |
| dual | decoder_read | 0.02932 (4) | 0.01777 (4) | 0.03178 (4) | 0.07135 (4) | 2/4 | 4 |
| flipped | decoder_query | 0.08584 (4) | 0.09520 (4) | 0.09779 (4) | 0.16149 (4) | 3/4 | 4 |
| flipped | presented_mesh_input | 0.03337 (4) | 0.05232 (4) | 0.08699 (4) | 0.10151 (4) | 4/4 | 4 |
| flipped | l5 | 0.12456 (4) | 0.12501 (4) | 0.05984 (4) | 0.09590 (4) | 1/4 | 4 |
| flipped | decoder_read | 0.03170 (4) | 0.05396 (4) | 0.07600 (4) | 0.08593 (4) | 4/4 | 4 |

### Expanded curriculum

Lexical controls passed 8/18. Ready words across both templates were black, white, John, Mark. Successful controls were black.0, black.2, white.0, white.2, John.0, John.2, Mark.0, Mark.2.

| Wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 36 | 360 | 64 | 72 |
| 2 | 36 | 360 | 61 | 72 |
| 3 | 36 | 360 | 51 | 72 |

| Family | Arm | N | Forward | Reverse | Exact | Pairs | Scenes | Swaps | Order flips | First | Absent | Address | Ready | Ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | stock | 64 | 3 | 6 | 9 | 0/32 | 0/16 | 1 | 9 | 64 | 0 | — | 6/32 | 790 |
| all | query | 64 | 3 | 6 | 9 | 0/32 | 0/16 | 1 | 11 | 64 | 0 | — | 6/32 | 808 |
| all | dual | 64 | 4 | 7 | 11 | 0/32 | 0/16 | 1 | 11 | 64 | 0 | 64 | 8/32 | 808 |
| all | flipped | 64 | 2 | 5 | 7 | 0/32 | 0/16 | 1 | 11 | 64 | 0 | 64 | 5/32 | 808 |
| act | stock | 16 | 0 | 2 | 2 | 0/8 | 0/4 | 1 | 5 | 16 | 0 | — | 2/8 | 179 |
| act | query | 16 | 0 | 2 | 2 | 0/8 | 0/4 | 1 | 5 | 16 | 0 | — | 2/8 | 186 |
| act | dual | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 1 | 4 | 16 | 0 | 16 | 3/8 | 186 |
| act | flipped | 16 | 0 | 2 | 2 | 0/8 | 0/4 | 1 | 5 | 16 | 0 | 16 | 2/8 | 186 |
| carry | stock | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 4/8 | 159 |
| carry | query | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 4/8 | 170 |
| carry | dual | 16 | 0 | 4 | 4 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | 16 | 4/8 | 170 |
| carry | flipped | 16 | 0 | 3 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 3/8 | 170 |
| paint | stock | 16 | 3 | 0 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | — | 240 |
| paint | query | 16 | 3 | 0 | 3 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | — | — | 240 |
| paint | dual | 16 | 3 | 0 | 3 | 0/8 | 0/4 | 0 | 4 | 16 | 0 | 16 | — | 240 |
| paint | flipped | 16 | 2 | 0 | 2 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | — | 240 |
| wear | stock | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 1 | 16 | 0 | — | 0/16 | 212 |
| wear | query | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 3 | 16 | 0 | — | 0/16 | 212 |
| wear | dual | 16 | 1 | 0 | 1 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 1/16 | 212 |
| wear | flipped | 16 | 0 | 0 | 0 | 0/8 | 0/4 | 0 | 2 | 16 | 0 | 16 | 0/16 | 212 |

| Arm | Direction | N | Missing | EOS miss | Other option | Outside pair | Positive gap / observed | Median rank | Nearer lexical read T/F/tie/missing |
|---|---|---|---|---|---|---|---|---|---|
| stock | left | 32 | 0 | 0 | 5 | 24 | 13/32 | 7.0 | 12/20/0/0 |
| stock | right | 32 | 0 | 0 | 7 | 19 | 16/32 | 3.5 | 17/15/0/0 |
| query | left | 32 | 0 | 0 | 5 | 24 | 13/32 | 7.0 | 12/20/0/0 |
| query | right | 32 | 0 | 0 | 7 | 19 | 16/32 | 3.5 | 16/16/0/0 |
| dual | left | 32 | 0 | 0 | 1 | 27 | 17/32 | 7.0 | 19/13/0/0 |
| dual | right | 32 | 0 | 0 | 6 | 19 | 18/32 | 3.5 | 19/13/0/0 |
| flipped | left | 32 | 0 | 0 | 5 | 25 | 11/32 | 7.0 | 9/23/0/0 |
| flipped | right | 32 | 0 | 0 | 7 | 20 | 15/32 | 5.0 | 13/19/0/0 |

| Dual vs | Exact gains | Exact losses | Paired first events | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 2 | 0 | 64 | 37 | 27 | 0.04101 |
| query | 2 | 0 | 64 | 55 | 9 | 0.11760 |
| flipped | 4 | 0 | 64 | 52 | 12 | 0.22902 |

Post-generation diagnostics. Both means a positive target-minus-foil score in both assignments of a fixed question. Neither requires two negative gaps. Missing events are excluded from score differences.

| Direction | Arm | Planned pairs | Joint events | Both | Neither |
|---|---|---|---|---|---|
| left | stock | 16 | 16 | 0 | 3 |
| left | query | 16 | 16 | 0 | 3 |
| left | dual | 16 | 16 | 2 | 1 |
| left | flipped | 16 | 16 | 0 | 5 |
| right | stock | 16 | 16 | 2 | 2 |
| right | query | 16 | 16 | 3 | 3 |
| right | dual | 16 | 16 | 3 | 1 |
| right | flipped | 16 | 16 | 2 | 3 |

| Direction | Dual vs | Joint events | Gap up | Gap down | Median change |
|---|---|---|---|---|---|
| left | query | 32 | 28 | 4 | 0.09745 |
| left | flipped | 32 | 27 | 5 | 0.18591 |
| right | query | 32 | 31 | 1 | 0.27777 |
| right | flipped | 32 | 32 | 0 | 0.53844 |

| Arm | Layer | Order | Swap | Both | Inverse | Order closer | Planned |
|---|---|---|---|---|---|---|---|
| stock | decoder_query | 0.10568 (16) | 0.11325 (16) | 0.11822 (16) | 0.09964 (16) | 6/16 | 16 |
| stock | presented_mesh_input | 0.07755 (16) | 0.06854 (16) | 0.08438 (16) | 0.08744 (16) | 6/16 | 16 |
| stock | l5 | 0.42006 (16) | 0.02022 (16) | 0.02318 (16) | 0.04432 (16) | 5/16 | 16 |
| stock | decoder_read | 0.04659 (16) | 0.03858 (16) | 0.04563 (16) | 0.04493 (16) | 6/16 | 16 |
| query | decoder_query | 0.09685 (16) | 0.09719 (16) | 0.10582 (16) | 0.17091 (16) | 6/16 | 16 |
| query | presented_mesh_input | 0.04942 (16) | 0.05350 (16) | 0.05571 (16) | 0.06040 (16) | 6/16 | 16 |
| query | l5 | 0.18440 (16) | 0.02374 (16) | 0.02055 (16) | 0.04016 (16) | 4/16 | 16 |
| query | decoder_read | 0.03009 (16) | 0.02740 (16) | 0.03448 (16) | 0.03080 (16) | 5/16 | 16 |
| dual | decoder_query | 0.09926 (16) | 0.16318 (16) | 0.18303 (16) | 0.11714 (16) | 10/16 | 16 |
| dual | presented_mesh_input | 0.04309 (16) | 0.05492 (16) | 0.05074 (16) | 0.06020 (16) | 10/16 | 16 |
| dual | l5 | 0.18421 (16) | 0.02373 (16) | 0.02061 (16) | 0.04224 (16) | 5/16 | 16 |
| dual | decoder_read | 0.02820 (16) | 0.02385 (16) | 0.03413 (16) | 0.03109 (16) | 10/16 | 16 |
| flipped | decoder_query | 0.09330 (16) | 0.12561 (16) | 0.18482 (16) | 0.23811 (16) | 10/16 | 16 |
| flipped | presented_mesh_input | 0.04662 (16) | 0.05614 (16) | 0.06586 (16) | 0.07369 (16) | 11/16 | 16 |
| flipped | l5 | 0.18474 (16) | 0.02374 (16) | 0.02062 (16) | 0.04224 (16) | 6/16 | 16 |
| flipped | decoder_read | 0.03026 (16) | 0.02746 (16) | 0.03650 (16) | 0.04080 (16) | 10/16 | 16 |

### Repeated wear panel after expansion

| Arm | Gains | Losses | Joint first events | Median margin change |
|---|---|---|---|---|
| stock | 0 | 0 | 14 | 1.06153 |
| query | 0 | 1 | 16 | 0.90391 |
| dual | 0 | 3 | 16 | 0.34813 |
| flipped | 0 | 0 | 16 | 1.00489 |

### Negative controls

| Case | Status | Any intervention | First event | Safe fallback |
|---|---|---|---|---|
| one_to_many | unsupported | False | True | True |
| many_to_one | unsupported | False | True | True |
| no_match | missing | True | True | True |
| two_rows | multiple | True | True | True |
| two_roles | multiple | True | True | True |
| foreign | unsupported | False | True | True |
