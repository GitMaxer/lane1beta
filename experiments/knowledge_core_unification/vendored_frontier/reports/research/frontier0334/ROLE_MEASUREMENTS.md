# Three-role extension · Native measurements

[Design](ROLE_SPACE.md) · [Interpretation](RESULTS.md)

Qualified instances 0/4. Narrow transfer did not pass. The instruction test did not pass.

Each owner contributes 36 questions, for 144 in total. Pairs means both directions correct. Assignments means the same request was correct on both assignments. Requests means both different role requests succeeded on the same cue in the same scene. Each has 18 opportunities per owner. Alternative means the other valid role output with EOS. First counts available first events, missing counts any missing decision. Second counts immediate EOS with the target uniquely second. Address checks the cue, row and requested role before any swap. Stock has no addressing module.

| Arm | Exact | Pairs | Assignments | Requests | Alternative | First | Missing | EOS | Second | Copies | Address |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 10 | 0 | 0 | 0 | 10 | 144 | 0 | 39 | 5 | 23 | 0 |
| direct | 72 | 22 | 19 | 22 | 3 | 144 | 0 | 60 | 48 | 3 | 144 |
| aligned | 103 | 40 | 40 | 40 | 4 | 144 | 0 | 24 | 21 | 4 | 144 |
| context | 91 | 31 | 31 | 32 | 4 | 144 | 0 | 25 | 14 | 2 | 144 |
| swap | 4 | 0 | 0 | 0 | 103 | 144 | 0 | 25 | 1 | 4 | 144 |

## Lexical agreement · exploratory

For each relational target word, ready means that both lexical controls were correct before the panel. Match means identical output IDs and termination to the indicated lexical control, even on errors. Wrong is the subset of matching rollouts with an incorrect answer. Query and read compare first-step hashes to the seen lexical prompt. Each word supplies four correlated questions per instance. This diagnostic has no effect on qualification or the decision.

| Owner | Arm | Ready exact | Other exact | Seen match | Seen wrong | Withheld match | Withheld wrong | Same query | Same read |
|---|---|---|---|---|---|---|---|---|---|
| All | stock | 10/100 | 0/44 | 38 | 28 | 38 | 28 | 0 | 0 |
| All | direct | 70/100 | 2/44 | 106 | 36 | 106 | 36 | 0 | 0 |
| All | aligned | 100/100 | 3/44 | 140 | 40 | 140 | 40 | 0 | 0 |
| All | context | 89/100 | 2/44 | 125 | 36 | 125 | 36 | 0 | 0 |
| All | swap | 4/100 | 0/44 | 28 | 24 | 28 | 24 | 0 | 0 |
| 1899 | aligned | 28/28 | 0/8 | 36 | 8 | 36 | 8 | 0 | 0 |
| 1900 | aligned | 32/32 | 0/4 | 36 | 4 | 36 | 4 | 0 | 0 |
| 1901 | aligned | 32/32 | 0/4 | 36 | 4 | 36 | 4 | 0 | 0 |
| 1902 | aligned | 8/8 | 3/28 | 32 | 24 | 32 | 24 | 0 | 0 |

The pooled totals include every owner. Below, each directional cell has six prompts. Order has six prompts and each other control has three. Same triple means all three instruction variants gave identical decisions. All exact means every instruction was obeyed. Query and read diversity count triples with three different hashes.

## Seed 1899

[All outputs](roles-1899.csv)

Lexical 14/18. Passed John.0, John.2, Mark.0, Mark.2, Paul.0, Paul.2, black.0, black.2, white.0, white.2, book.0, book.2, ball.0, ball.2. Input rank 8, prepared rank 8.

| Arm | Exact | Pairs | Assignments | Requests | Alternative | First | Missing | EOS | Second | Copies | Address |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 4 | 0 | 0 | 0 | 4 | 36 | 0 | 0 | 0 | 6 | 0 |
| direct | 30 | 12 | 12 | 12 | 0 | 36 | 0 | 6 | 2 | 0 | 36 |
| aligned | 28 | 11 | 10 | 11 | 2 | 36 | 0 | 0 | 0 | 2 | 36 |
| context | 28 | 11 | 10 | 11 | 2 | 36 | 0 | 0 | 0 | 2 | 36 |
| swap | 2 | 0 | 0 | 0 | 28 | 36 | 0 | 0 | 0 | 2 | 36 |

| Arm | person → color | person → object | color → person | color → object | object → person | object → color |
|---|---|---|---|---|---|---|
| stock | 0 | 2 | 0 | 2 | 0 | 0 |
| direct | 4 | 5 | 6 | 5 | 6 | 4 |
| aligned | 4 | 4 | 6 | 4 | 6 | 4 |
| context | 4 | 4 | 6 | 4 | 6 | 4 |
| swap | 0 | 0 | 1 | 0 | 1 | 0 |

| Arm | Order exact | Order same | Joint exact | Joint address | Fallback | Silent | Two | Same triple | All exact | Query diversity | Read diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 0 | 1 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 0 |
| direct | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| aligned | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| context | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 3 | 3 |

## Seed 1900

[All outputs](roles-1900.csv)

Lexical 16/18. Passed John.0, John.2, Mark.0, Mark.2, Paul.0, Paul.2, black.0, black.2, white.0, white.2, book.0, book.2, ball.0, ball.2, bag.0, bag.2. Input rank 8, prepared rank 8.

| Arm | Exact | Pairs | Assignments | Requests | Alternative | First | Missing | EOS | Second | Copies | Address |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 4 | 0 | 0 | 0 | 4 | 36 | 0 | 0 | 0 | 7 | 0 |
| direct | 16 | 4 | 2 | 4 | 1 | 36 | 0 | 16 | 16 | 1 | 36 |
| aligned | 32 | 14 | 14 | 14 | 1 | 36 | 0 | 0 | 0 | 1 | 36 |
| context | 24 | 8 | 8 | 8 | 0 | 36 | 0 | 0 | 0 | 0 | 36 |
| swap | 1 | 0 | 0 | 0 | 32 | 36 | 0 | 0 | 0 | 1 | 36 |

| Arm | person → color | person → object | color → person | color → object | object → person | object → color |
|---|---|---|---|---|---|---|
| stock | 0 | 0 | 2 | 0 | 2 | 0 |
| direct | 2 | 2 | 4 | 2 | 4 | 2 |
| aligned | 4 | 6 | 6 | 6 | 6 | 4 |
| context | 4 | 2 | 6 | 2 | 6 | 4 |
| swap | 0 | 1 | 0 | 0 | 0 | 0 |

| Arm | Order exact | Order same | Joint exact | Joint address | Fallback | Silent | Two | Same triple | All exact | Query diversity | Read diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 3 | 1 | 0 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| direct | 4 | 6 | 2 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| aligned | 6 | 6 | 2 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| context | 4 | 5 | 2 | 3 | 3 | 0 | 0 | 3 | 0 | 3 | 3 |

## Seed 1901

[All outputs](roles-1901.csv)

Lexical 16/18. Passed John.0, John.2, Mark.0, Mark.2, Paul.0, Paul.2, black.0, black.2, white.0, white.2, book.0, book.2, ball.0, ball.2, bag.0, bag.2. Input rank 8, prepared rank 8.

| Arm | Exact | Pairs | Assignments | Requests | Alternative | First | Missing | EOS | Second | Copies | Address |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 2 | 0 | 0 | 0 | 2 | 36 | 0 | 3 | 1 | 10 | 0 |
| direct | 20 | 6 | 4 | 6 | 2 | 36 | 0 | 8 | 8 | 2 | 36 |
| aligned | 32 | 14 | 14 | 14 | 1 | 36 | 0 | 0 | 0 | 1 | 36 |
| context | 29 | 12 | 11 | 12 | 2 | 36 | 0 | 0 | 0 | 0 | 36 |
| swap | 1 | 0 | 0 | 0 | 32 | 36 | 0 | 0 | 0 | 1 | 36 |

| Arm | person → color | person → object | color → person | color → object | object → person | object → color |
|---|---|---|---|---|---|---|
| stock | 1 | 0 | 0 | 0 | 0 | 1 |
| direct | 2 | 4 | 4 | 4 | 4 | 2 |
| aligned | 4 | 6 | 6 | 6 | 6 | 4 |
| context | 4 | 4 | 6 | 5 | 6 | 4 |
| swap | 0 | 1 | 0 | 0 | 0 | 0 |

| Arm | Order exact | Order same | Joint exact | Joint address | Fallback | Silent | Two | Same triple | All exact | Query diversity | Read diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 0 | 1 | 0 | 3 | 0 | 0 | 1 | 0 | 0 | 0 |
| direct | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| aligned | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 |
| context | 6 | 6 | 3 | 3 | 3 | 0 | 0 | 3 | 0 | 3 | 3 |

## Seed 1902

[All outputs](roles-1902.csv)

Lexical 4/18. Passed Mark.0, Mark.2, Paul.0, Paul.2. Input rank 8, prepared rank 8.

| Arm | Exact | Pairs | Assignments | Requests | Alternative | First | Missing | EOS | Second | Copies | Address |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 36 | 4 | 0 | 0 |
| direct | 6 | 0 | 1 | 0 | 0 | 36 | 0 | 30 | 22 | 0 | 36 |
| aligned | 11 | 1 | 2 | 1 | 0 | 36 | 0 | 24 | 21 | 0 | 36 |
| context | 10 | 0 | 2 | 1 | 0 | 36 | 0 | 25 | 14 | 0 | 36 |
| swap | 0 | 0 | 0 | 0 | 11 | 36 | 0 | 25 | 1 | 0 | 36 |

| Arm | person → color | person → object | color → person | color → object | object → person | object → color |
|---|---|---|---|---|---|---|
| stock | 0 | 0 | 0 | 0 | 0 | 0 |
| direct | 0 | 0 | 3 | 0 | 3 | 0 |
| aligned | 0 | 2 | 4 | 1 | 4 | 0 |
| context | 0 | 1 | 4 | 1 | 4 | 0 |
| swap | 0 | 0 | 0 | 0 | 0 | 0 |

| Arm | Order exact | Order same | Joint exact | Joint address | Fallback | Silent | Two | Same triple | All exact | Query diversity | Read diversity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 4 | 0 | 0 | 3 | 3 | 0 | 3 | 0 | 0 | 0 |
| direct | 0 | 6 | 0 | 3 | 3 | 2 | 0 | 3 | 0 | 0 | 0 |
| aligned | 0 | 6 | 0 | 3 | 3 | 2 | 0 | 3 | 0 | 0 | 0 |
| context | 0 | 6 | 0 | 3 | 3 | 2 | 0 | 3 | 0 | 3 | 3 |
