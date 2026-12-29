# Frontier 03.3.5 · Measurements

[Lexical protocol](README.md) · [Episode protocol](EPISODE.md) · [Receipts](audit.json)

Exact includes EOS. Every linked instance contains all decisions in CSV form. Primary and context studies have different training methods and denominators. None of the repeated checks enter accuracy counts.

## Fixed decisions

| Check | Result |
|---|---|
| Lexical separation | passed |
| Transport on native | passed |
| Transport on contrast | unmet |
| Primary instruction triples | unmet |
| Context dependence | passed |
| Two-phase instructions | unmet |

## Vocabulary and CA3

Raw removes the sensory hook at evaluation. Before uses the training condition. Short counts red and bag on both prompts. The last two columns give a common CA3 index only if both prompts agree on a single nonnegative index. Distinct counts unique consistent poles out of nine words.

| Instance | Raw /18 | Before /18 | Seen /9 | Withheld /9 | Short /4 | Distinct | Red | Bag | CA3 size | Prepared rank |
|---|---|---|---|---|---|---|---|---|---|---|
| [1903-contrast](decisions-1903-contrast.csv) | 18 | 18 | 9 | 9 | 4 | 9 | 4 | 7 | 18 | 9 |
| [1903-native](decisions-1903-native.csv) | 16 | 16 | 8 | 8 | 2 | 8 | 4 | 4 | 16 | 8 |
| [1904-contrast](decisions-1904-contrast.csv) | 18 | 18 | 9 | 9 | 4 | 9 | 4 | 7 | 18 | 9 |
| [1904-native](decisions-1904-native.csv) | 16 | 16 | 8 | 8 | 2 | 8 | 4 | 4 | 16 | 8 |
| [1905-contrast](decisions-1905-contrast.csv) | 18 | 18 | 9 | 9 | 4 | 9 | 4 | 7 | 18 | 9 |
| [1905-native](decisions-1905-native.csv) | 16 | 16 | 8 | 8 | 2 | 8 | 4 | 4 | 16 | 8 |
| [1906-contrast](decisions-1906-contrast.csv) | 18 | 18 | 9 | 9 | 4 | 9 | 4 | 7 | 18 | 9 |
| [1906-native](decisions-1906-native.csv) | 14 | 14 | 7 | 7 | 2 | 8 | 4 | 4 | 16 | 8 |

| Seed | Short change | Other change | New lexical hits | Lost lexical hits |
|---|---|---|---|---|
| 1903 | 2 | 0 | bag.0, bag.2 | — |
| 1904 | 2 | 0 | bag.0, bag.2 | — |
| 1905 | 2 | 0 | bag.0, bag.2 | — |
| 1906 | 2 | 2 | bag.0, bag.2, white.0, white.2 | — |

## Three-role questions

Each instance contributes 36 ordinary questions, 18 reciprocal pairs, 18 same-cue pairs across assignments and 18 same-cue pairs across requests. Second is the subset of immediate stops where the intended token was uniquely second. Missing includes any absent decision. Folds counts audited omissions. Poles counts accepted bank reads. Stock has no external address. Other inapplicable counts are also zero.

### Native · 144 questions per arm

| Arm | Exact | Pairs | Assignments | Requests | EOS | Second | Missing | Address | Folds | Poles |
|---|---|---|---|---|---|---|---|---|---|---|
| stock | 13 | 0 | 0 | 0 | 36 | 5 | 0 | 0 | 0 | 0 |
| direct | 100 | 36 | 34 | 36 | 28 | 26 | 0 | 144 | 0 | 0 |
| full | 128 | 56 | 56 | 56 | 0 | 0 | 0 | 144 | 0 | 0 |
| shuffle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 144 | 0 | 0 |
| omit | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 144 | 144 | 0 |
| transport | 124 | 52 | 54 | 52 | 0 | 0 | 0 | 144 | 144 | 0 |
| bank | 116 | 47 | 44 | 47 | 12 | 10 | 0 | 144 | 0 | 100 |

| Arm | John /16 | Mark /16 | Paul /16 | black /16 | white /16 | red /16 | book /16 | ball /16 | bag /16 |
|---|---|---|---|---|---|---|---|---|---|
| stock | 0 | 0 | 0 | 0 | 2 | 3 | 6 | 2 | 0 |
| direct | 12 | 12 | 8 | 16 | 16 | 8 | 12 | 14 | 2 |
| full | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 0 |
| shuffle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| omit | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| transport | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 12 | 0 |
| bank | 12 | 16 | 16 | 16 | 16 | 8 | 16 | 14 | 2 |

Match the same request on the same instance. Rescue counts direct immediate stops followed by exact transport. New stop counts any direct response other than an immediate stop that becomes an immediate stop. Red and bag have eight queries per instance combined.

| Instance | stock | direct | full | shuffle | omit | transport | bank | Gained | Lost | Rescue | New stop | Short transport |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [1903-native](decisions-1903-native.csv) | 2 | 32 | 32 | 0 | 4 | 32 | 32 | 0 | 0 | 0 | 0 | 4 |
| [1904-native](decisions-1904-native.csv) | 4 | 24 | 32 | 0 | 4 | 32 | 32 | 10 | 2 | 10 | 0 | 4 |
| [1905-native](decisions-1905-native.csv) | 2 | 16 | 32 | 0 | 4 | 28 | 24 | 16 | 4 | 16 | 0 | 4 |
| [1906-native](decisions-1906-native.csv) | 5 | 28 | 32 | 0 | 4 | 32 | 28 | 4 | 0 | 0 | 0 | 4 |

| Instance | stock pairs | direct pairs | full pairs | shuffle pairs | omit pairs | transport pairs | bank pairs |
|---|---|---|---|---|---|---|---|
| [1903-native](decisions-1903-native.csv) | 0 | 14 | 14 | 0 | 0 | 14 | 14 |
| [1904-native](decisions-1904-native.csv) | 0 | 7 | 14 | 0 | 0 | 14 | 14 |
| [1905-native](decisions-1905-native.csv) | 0 | 4 | 14 | 0 | 0 | 10 | 8 |
| [1906-native](decisions-1906-native.csv) | 0 | 11 | 14 | 0 | 0 | 14 | 11 |

### Contrast · 144 questions per arm

| Arm | Exact | Pairs | Assignments | Requests | EOS | Second | Missing | Address | Folds | Poles |
|---|---|---|---|---|---|---|---|---|---|---|
| stock | 8 | 0 | 0 | 0 | 68 | 8 | 0 | 0 | 0 | 0 |
| direct | 134 | 62 | 64 | 62 | 10 | 10 | 0 | 144 | 0 | 0 |
| full | 144 | 72 | 72 | 72 | 0 | 0 | 0 | 144 | 0 | 0 |
| shuffle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 144 | 0 | 0 |
| omit | 2 | 0 | 0 | 0 | 77 | 8 | 0 | 144 | 144 | 0 |
| transport | 144 | 72 | 72 | 72 | 0 | 0 | 0 | 144 | 144 | 0 |
| bank | 134 | 62 | 64 | 62 | 10 | 10 | 0 | 144 | 0 | 0 |

| Arm | John /16 | Mark /16 | Paul /16 | black /16 | white /16 | red /16 | book /16 | ball /16 | bag /16 |
|---|---|---|---|---|---|---|---|---|---|
| stock | 2 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| direct | 16 | 16 | 16 | 16 | 16 | 16 | 14 | 12 | 12 |
| full | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| shuffle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| omit | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| transport | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 16 |
| bank | 16 | 16 | 16 | 16 | 16 | 16 | 14 | 12 | 12 |

Match the same request on the same instance. Rescue counts direct immediate stops followed by exact transport. New stop counts any direct response other than an immediate stop that becomes an immediate stop. Red and bag have eight queries per instance combined.

| Instance | stock | direct | full | shuffle | omit | transport | bank | Gained | Lost | Rescue | New stop | Short transport |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [1903-contrast](decisions-1903-contrast.csv) | 4 | 36 | 36 | 0 | 0 | 36 | 36 | 0 | 0 | 0 | 0 | 8 |
| [1904-contrast](decisions-1904-contrast.csv) | 2 | 34 | 36 | 0 | 0 | 36 | 34 | 2 | 0 | 2 | 0 | 8 |
| [1905-contrast](decisions-1905-contrast.csv) | 2 | 36 | 36 | 0 | 2 | 36 | 36 | 0 | 0 | 0 | 0 | 8 |
| [1906-contrast](decisions-1906-contrast.csv) | 0 | 28 | 36 | 0 | 0 | 36 | 28 | 8 | 0 | 8 | 0 | 8 |

| Instance | stock pairs | direct pairs | full pairs | shuffle pairs | omit pairs | transport pairs | bank pairs |
|---|---|---|---|---|---|---|---|
| [1903-contrast](decisions-1903-contrast.csv) | 0 | 18 | 18 | 0 | 0 | 18 | 18 |
| [1904-contrast](decisions-1904-contrast.csv) | 0 | 16 | 18 | 0 | 0 | 18 | 16 |
| [1905-contrast](decisions-1905-contrast.csv) | 0 | 18 | 18 | 0 | 0 | 18 | 18 |
| [1906-contrast](decisions-1906-contrast.csv) | 0 | 10 | 18 | 0 | 0 | 18 | 10 |

## Alignment and controls

Median across the nine target identities. These are geometric comparisons at the isolated inputs. Only the full condition has correctly paired in-sample targets. Both omit and transport withhold the activation being compared. Training reads include all CA3 attempts, potentially several per utterance.

| Instance | Training reads | Adjusted | Before adjusted | Gain | Full | Shuffle | Omit | Transport |
|---|---|---|---|---|---|---|---|---|
| [1903-contrast](decisions-1903-contrast.csv) | 186 | 186 | 18 | 0.7970 | 0.9996 | 0.3896 | 0.6456 | 0.9986 |
| [1903-native](decisions-1903-native.csv) | 0 | 0 | 0 | 0.2858 | 0.9999 | 0.8818 | 0.9272 | 0.9883 |
| [1904-contrast](decisions-1904-contrast.csv) | 186 | 186 | 18 | 0.8430 | 0.9996 | 0.2994 | 0.4550 | 0.9980 |
| [1904-native](decisions-1904-native.csv) | 0 | 0 | 0 | 0.3037 | 0.9998 | 0.8908 | 0.9201 | 0.9884 |
| [1905-contrast](decisions-1905-contrast.csv) | 186 | 186 | 18 | 0.8381 | 0.9995 | 0.3487 | 0.6146 | 0.9988 |
| [1905-native](decisions-1905-native.csv) | 0 | 0 | 0 | 0.3050 | 0.9998 | 0.8886 | 0.9245 | 0.9880 |
| [1906-contrast](decisions-1906-contrast.csv) | 186 | 186 | 18 | 0.8699 | 0.9997 | 0.2834 | 0.5254 | 0.9992 |
| [1906-native](decisions-1906-native.csv) | 0 | 0 | 0 | 0.3018 | 0.9998 | 0.8958 | 0.9222 | 0.9898 |

| Cohort | Arm | Joint address | Joint exact | Fallback | Ordinary | Silence | Two | Identical | Triple |
|---|---|---|---|---|---|---|---|---|---|
| native | stock | 0 | 2 | 12 | 1 | 3 | 0 | 4 | 0 |
| native | transport | 12 | 12 | 12 | 11 | 0 | 0 | 12 | 0 |
| native | bank | 12 | 11 | 12 | 12 | 0 | 0 | 12 | 0 |
| contrast | stock | 0 | 2 | 12 | 0 | 6 | 0 | 6 | 0 |
| contrast | transport | 12 | 12 | 12 | 12 | 0 | 0 | 12 | 0 |
| contrast | bank | 12 | 11 | 12 | 11 | 1 | 0 | 12 | 0 |

All control columns above are out of 12. Identical counts triples with the same IDs on all requests. Triple requires all three exact. Fallback requires abstention and stock parity. Full per-instance measurements are in audit.json.

## Separate contextual study

Both raw and assisted imitation use the taught phrases. Each column has nine opportunities. The memory was built from supplied observations outside the organism. Only the assisted arms have access to those observations.

| Instance | Raw single | Raw double | Assisted single | Assisted double | Confirmed | Pending | Conflict |
|---|---|---|---|---|---|---|---|
| [1907](decisions-1907.csv) | 6 | 0 | 8 | 0 | 6 | 1 | 1 |
| [1908](decisions-1908.csv) | 5 | 1 | 9 | 1 | 6 | 1 | 1 |
| [1909](decisions-1909.csv) | 5 | 1 | 9 | 1 | 6 | 1 | 1 |

Ordinary questions only. Other context counts exact responses for the alternative context with cue and request held fixed. Rotate uses an 18-request subset with no reciprocal pairs. Matched bound is the bound score on the same subset as each arm.

| Instance | Arm | N | Address | Exact | Pairs | EOS | Missing | Other context | Matched bound |
|---|---|---|---|---|---|---|---|---|---|
| [1907](decisions-1907.csv) | stock | 36 | 0 | 0 | 0 | 7 | 0 | 0 | 32 |
| [1907](decisions-1907.csv) | content | 36 | 36 | 32 | 14 | 4 | 0 | 0 | 32 |
| [1907](decisions-1907.csv) | bound | 36 | 36 | 32 | 14 | 4 | 0 | 0 | 32 |
| [1907](decisions-1907.csv) | exchange | 36 | 36 | 0 | 0 | 4 | 0 | 32 | 32 |
| [1907](decisions-1907.csv) | rotate | 18 | 18 | 0 | 0 | 18 | 0 | 0 | 16 |
| [1908](decisions-1908.csv) | stock | 36 | 0 | 1 | 0 | 1 | 12 | 1 | 36 |
| [1908](decisions-1908.csv) | content | 36 | 36 | 36 | 18 | 0 | 0 | 0 | 36 |
| [1908](decisions-1908.csv) | bound | 36 | 36 | 36 | 18 | 0 | 0 | 0 | 36 |
| [1908](decisions-1908.csv) | exchange | 36 | 36 | 0 | 0 | 0 | 0 | 36 | 36 |
| [1908](decisions-1908.csv) | rotate | 18 | 18 | 0 | 0 | 18 | 0 | 0 | 18 |
| [1909](decisions-1909.csv) | stock | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 36 |
| [1909](decisions-1909.csv) | content | 36 | 36 | 36 | 18 | 0 | 0 | 0 | 36 |
| [1909](decisions-1909.csv) | bound | 36 | 36 | 36 | 18 | 0 | 0 | 0 | 36 |
| [1909](decisions-1909.csv) | exchange | 36 | 36 | 0 | 0 | 0 | 0 | 36 | 36 |
| [1909](decisions-1909.csv) | rotate | 18 | 18 | 0 | 0 | 18 | 0 | 0 | 18 |

Each instance has 18 matched triples. Joint silence requires both an exact ordinary response and silence. Complete requires the correct two-word sequence as well. The last three columns count complete triples by source role, six each.

| Instance | Arm | Fallback /4 | Ordinary | Silence | Joint silence | Two | Identical | Complete | Person | Color | Object |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [1907](decisions-1907.csv) | stock | 4 | 0 | 6 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| [1907](decisions-1907.csv) | content | 4 | 16 | 2 | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| [1907](decisions-1907.csv) | bound | 4 | 16 | 18 | 16 | 0 | 2 | 0 | 0 | 0 | 0 |
| [1908](decisions-1908.csv) | stock | 4 | 1 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| [1908](decisions-1908.csv) | content | 4 | 18 | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| [1908](decisions-1908.csv) | bound | 4 | 18 | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| [1909](decisions-1909.csv) | stock | 4 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| [1909](decisions-1909.csv) | content | 4 | 18 | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| [1909](decisions-1909.csv) | bound | 4 | 18 | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |

## Native rollouts and teaching

Each run includes controls and lexical rechecks. Extra windows are counted on all recorded responses. A learned stop can be immediate. Budget means the third decision was reached with no learned termination.

| Instance | Recorded | Learned stop | Missing | Budget | Extra windows | Presentations | Training ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|---|---|---|---|---|
| [1903-contrast](decisions-1903-contrast.csv) | 333 | 333 | 0 | 0 | 5 | 162 | 1620 | 289 | 324 |
| [1903-native](decisions-1903-native.csv) | 333 | 333 | 0 | 0 | 51 | 162 | 1620 | 292 | 324 |
| [1904-contrast](decisions-1904-contrast.csv) | 333 | 333 | 0 | 0 | 2 | 162 | 1620 | 300 | 324 |
| [1904-native](decisions-1904-native.csv) | 333 | 333 | 0 | 0 | 0 | 162 | 1620 | 290 | 324 |
| [1905-contrast](decisions-1905-contrast.csv) | 333 | 333 | 0 | 0 | 182 | 162 | 1620 | 301 | 324 |
| [1905-native](decisions-1905-native.csv) | 333 | 333 | 0 | 0 | 14 | 162 | 1620 | 291 | 324 |
| [1906-contrast](decisions-1906-contrast.csv) | 333 | 333 | 0 | 0 | 0 | 162 | 1620 | 293 | 324 |
| [1906-native](decisions-1906-native.csv) | 333 | 328 | 5 | 0 | 332 | 162 | 1620 | 281 | 324 |
| [1907](decisions-1907.csv) | 336 | 336 | 0 | 0 | 124 | 180 | 2160 | 333 | 450 |
| [1908](decisions-1908.csv) | 336 | 300 | 36 | 0 | 241 | 180 | 2160 | 355 | 450 |
| [1909](decisions-1909.csv) | 336 | 336 | 0 | 0 | 74 | 180 | 2160 | 351 | 450 |
