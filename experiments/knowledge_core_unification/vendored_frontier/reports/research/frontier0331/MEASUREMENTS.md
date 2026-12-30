# Native measurements · Frontier 03.3.1

[Methods and limits](METHODS.md) · [Decision ledger](decisions.csv) · [Run 52412845415](https://github.com/GitMaxer/lane1beta/actions/runs/52412845415)

## Seed 1885

Acquisition and retention. Fresh 0/8, after the three lexical waves 8/8, bound control 8/8. A qualified.

| Wave | Presentations | Physical ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 22 | 24 |
| 3 | 12 | 120 | 23 | 24 |

### Free decisions

| Arm | Exact + EOS /24 | First events /24 | Addressed /24 | Applied /24 | Objects /6 | Names /6 | New objects /6 | New names /6 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 12 | 24 | 0 | 0 | 3 | 3 | 3 | 3 | 264 |
| query | 14 | 24 | 24 | 24 | 4 | 4 | 3 | 3 | 264 |
| bound | 21 | 24 | 24 | 24 | 6 | 6 | 5 | 4 | 264 |
| crossed | 0 | 24 | 24 | 24 | 0 | 0 | 0 | 0 | 261 |

The query arm logs addresses for diagnostics but uses only the question trace. The stock arm bypasses address calculation.

| Bound vs | Gains | Losses | Decision changes | Paired first events | Median target margin change |
|---|---|---|---|---|---|
| stock | 11 | 2 | 13 | 24 | 0.99486 |
| query | 7 | 0 | 7 | 24 | 0.94744 |
| crossed | 21 | 0 | 21 | 24 | 1.79156 |

Median margin change uses the target against the highest competing token, over jointly eventful first decisions only.

- Bound vs stock. Gained names.base.1, names.para.1, names.swap.0, new_names.base.1, new_names.para.1, new_names.swap.0, new_objects.base.1, new_objects.para.1, objects.base.1, objects.para.1, objects.swap.0. Lost new_names.base.0, new_names.para.0.
- Bound vs query. Gained names.swap.0, names.swap.1, new_names.swap.1, new_objects.base.1, new_objects.para.1, objects.swap.0, objects.swap.1. Lost none.
- Bound vs crossed. Gained names.base.0, names.base.1, names.para.0, names.para.1, names.swap.0, names.swap.1, new_names.base.1, new_names.para.1, new_names.swap.0, new_names.swap.1, new_objects.base.0, new_objects.base.1, new_objects.para.0, new_objects.para.1, new_objects.swap.1, objects.base.0, objects.base.1, objects.para.0, objects.para.1, objects.swap.0, objects.swap.1. Lost none.

### Physical geometry

Counts include missing pairs in the predetermined totals. Distances are median relative L2 over measurable pairs only. Positive requires strict opposing margins in both directions. Joint changes the focus and clause order.

| Arm | Contrast | Pairs | Reads | Exact collisions | Query | Mesh input | L5 | Read | Positive | Both exact |
|---|---|---|---|---|---|---|---|---|---|---|
| stock | assignment | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09883 | 0.02662 | 0 | 0 |
| stock | para | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09883 | 0.02662 | — | 4 |
| stock | focus | 12 | 12 | 12 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0 | 0 |
| stock | joint | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09883 | 0.02662 | 0 | 0 |
| query | assignment | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09869 | 0.02719 | 0 | 0 |
| query | para | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09869 | 0.02719 | — | 6 |
| query | focus | 12 | 12 | 0 | 0.14483 | 0.20199 | 0.00052 | 0.14244 | 4 | 4 |
| query | joint | 8 | 8 | 0 | 0.14483 | 0.20199 | 0.09897 | 0.14345 | 4 | 4 |
| bound | assignment | 8 | 8 | 0 | 0.19175 | 0.43743 | 0.09874 | 0.30874 | 6 | 6 |
| bound | para | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09862 | 0.02761 | — | 7 |
| bound | focus | 12 | 12 | 0 | 0.37461 | 0.48523 | 0.00098 | 0.32344 | 9 | 9 |
| bound | joint | 8 | 8 | 0 | 0.38176 | 0.45018 | 0.09942 | 0.30433 | 6 | 6 |
| crossed | assignment | 8 | 8 | 0 | 0.19398 | 0.51661 | 0.09889 | 0.36008 | 0 | 0 |
| crossed | para | 8 | 8 | 0 | 0.00000 | 0.00000 | 0.09878 | 0.02805 | — | 0 |
| crossed | focus | 12 | 12 | 0 | 0.19789 | 0.52097 | 0.00047 | 0.36067 | 0 | 0 |
| crossed | joint | 8 | 8 | 0 | 0.19563 | 0.51702 | 0.09918 | 0.35968 | 0 | 0 |

| Arm | Paraphrase closer than assignment /8 | Available /8 |
|---|---|---|
| stock | 0 | 8 |
| query | 0 | 8 |
| bound | 8 | 8 |
| crossed | 8 | 8 |

### Constructed worlds on actual activity

Each cell uses 96 correlated, offline lookups. The four numbers are correct / wrong / weak or ambiguous / unavailable. Base is the reference self-read. Para changes clause order. Swap exchanges the properties while retaining entity identity.

| Arm | Layer | Base | Para | Swap | Base tensor gap (median) | Zero / observed triples |
|---|---|---|---|---|---|---|
| stock | raw_prompt | 16/0/80/0 | 16/0/80/0 | 16/0/80/0 | 0.00514 | 0/4 |
| stock | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| stock | decoder_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| stock | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| stock | decoder_read | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| query | raw_prompt | 16/0/80/0 | 16/0/80/0 | 16/0/80/0 | 0.00514 | 0/4 |
| query | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| query | decoder_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00045 | 0/4 |
| query | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 0/4 |
| query | decoder_read | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00026 | 0/4 |
| bound | raw_prompt | 16/0/80/0 | 16/0/80/0 | 16/0/80/0 | 0.00514 | 0/4 |
| bound | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| bound | decoder_query | 96/0/0/0 | 0/0/96/0 | 96/0/0/0 | 0.00740 | 0/4 |
| bound | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 0/4 |
| bound | decoder_read | 16/0/80/0 | 4/0/92/0 | 16/0/80/0 | 0.00439 | 0/4 |
| crossed | raw_prompt | 16/0/80/0 | 16/0/80/0 | 16/0/80/0 | 0.00514 | 0/4 |
| crossed | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| crossed | decoder_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00094 | 0/4 |
| crossed | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 0/4 |
| crossed | decoder_read | 16/0/80/0 | 16/0/80/0 | 16/0/80/0 | 0.00564 | 0/4 |

### Free responses

The ledger contains the complete escaped output, decision IDs, eventless counts, ranks, margins, control outputs and physical ticks. The table shows the emitted content with the EOS marker removed for readability. An asterisk marks exact + EOS. Empty output is ∅.

| Case | Target | stock | query | bound | crossed |
|---|---|---|---|---|---|
| objects.base.0 | black | `black` * | `black` * | `black` * | `white` |
| objects.base.1 | white | `black` | `white` * | `white` * | `black` |
| objects.swap.0 | white | `black` | `black` | `white` * | `black` |
| objects.swap.1 | black | `black` * | `white` | `black` * | `white` |
| objects.para.0 | black | `black` * | `black` * | `black` * | `white` |
| objects.para.1 | white | `black` | `white` * | `white` * | `black` |
| names.base.0 | black | `black` * | `black` * | `black` * | `white` |
| names.base.1 | white | `black` | `white` * | `white` * | `black` |
| names.swap.0 | white | `black` | `black` | `white` * | `black` |
| names.swap.1 | black | `black` * | `white` | `black` * | `white` |
| names.para.0 | black | `black` * | `black` * | `black` * | `white` |
| names.para.1 | white | `black` | `white` * | `white` * | `black` |
| new_objects.base.0 | black | `black` * | `black` * | `black` * | `white` |
| new_objects.base.1 | white | `black` | `black` | `white` * | `black` |
| new_objects.swap.0 | white | `black` | `black` | `black` | `black` |
| new_objects.swap.1 | black | `black` * | `black` * | `black` * | `white` |
| new_objects.para.0 | black | `black` * | `black` * | `black` * | `white` |
| new_objects.para.1 | white | `black` | `black` | `white` * | `black` |
| new_names.base.0 | black | `black` * | `white` | `white` | `white` |
| new_names.base.1 | white | `black` | `white` * | `white` * | `black` |
| new_names.swap.0 | white | `black` | `white` * | `white` * | `black` |
| new_names.swap.1 | black | `black` * | `white` | `black` * | `white` |
| new_names.para.0 | black | `black` * | `white` | `white` | `white` |
| new_names.para.1 | white | `black` | `white` * | `white` * | `black` |

## Seed 1886

Acquisition and retention. Fresh 0/8, after the three lexical waves 2/8, bound control 2/8. A did not qualify.

| Wave | Presentations | Physical ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 21 | 24 |
| 3 | 12 | 120 | 23 | 24 |

### Free decisions

| Arm | Exact + EOS /24 | First events /24 | Addressed /24 | Applied /24 | Objects /6 | Names /6 | New objects /6 | New names /6 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 8 | 18 | 0 | 0 | 2 | 1 | 3 | 2 | 220 |
| query | 11 | 24 | 24 | 24 | 3 | 2 | 3 | 3 | 238 |
| bound | 14 | 24 | 24 | 24 | 3 | 2 | 3 | 6 | 239 |
| crossed | 9 | 24 | 24 | 24 | 3 | 2 | 3 | 1 | 238 |

The query arm logs addresses for diagnostics but uses only the question trace. The stock arm bypasses address calculation.

| Bound vs | Gains | Losses | Decision changes | Paired first events | Median target margin change |
|---|---|---|---|---|---|
| stock | 6 | 0 | 9 | 18 | 0.25471 |
| query | 3 | 0 | 3 | 24 | 0.18779 |
| crossed | 5 | 0 | 5 | 24 | 0.68036 |

Median margin change uses the target against the highest competing token, over jointly eventful first decisions only.

- Bound vs stock. Gained names.swap.1, new_names.base.1, new_names.para.1, new_names.swap.0, new_names.swap.1, objects.swap.1. Lost none.
- Bound vs query. Gained new_names.base.1, new_names.para.1, new_names.swap.0. Lost none.
- Bound vs crossed. Gained new_names.base.0, new_names.base.1, new_names.para.0, new_names.para.1, new_names.swap.0. Lost none.

### Physical geometry

Counts include missing pairs in the predetermined totals. Distances are median relative L2 over measurable pairs only. Positive requires strict opposing margins in both directions. Joint changes the focus and clause order.

| Arm | Contrast | Pairs | Reads | Exact collisions | Query | Mesh input | L5 | Read | Positive | Both exact |
|---|---|---|---|---|---|---|---|---|---|---|
| stock | assignment | 8 | 3 | 0 | 0.42573 | 0.55014 | 2.00000 | 0.05635 | 0 | 0 |
| stock | para | 8 | 7 | 3 | 0.00000 | 0.00000 | 0.00016 | 0.05635 | — | 3 |
| stock | focus | 12 | 8 | 8 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0 | 0 |
| stock | joint | 8 | 7 | 3 | 0.00000 | 0.00000 | 0.00016 | 0.05635 | 0 | 0 |
| query | assignment | 8 | 8 | 0 | 0.37319 | 0.46677 | 0.00004 | 0.41995 | 2 | 2 |
| query | para | 8 | 8 | 3 | 0.00000 | 0.00000 | 0.00004 | 0.05663 | — | 3 |
| query | focus | 12 | 12 | 0 | 0.12789 | 0.06392 | 0.00001 | 0.06006 | 0 | 0 |
| query | joint | 8 | 8 | 0 | 0.12783 | 0.06392 | 0.00006 | 0.06699 | 0 | 0 |
| bound | assignment | 8 | 8 | 0 | 0.20223 | 0.52828 | 0.00131 | 0.44107 | 4 | 4 |
| bound | para | 8 | 8 | 3 | 0.00000 | 0.00000 | 0.00006 | 0.05989 | — | 4 |
| bound | focus | 12 | 12 | 0 | 0.35656 | 0.27988 | 0.00086 | 0.20006 | 3 | 3 |
| bound | joint | 8 | 8 | 0 | 0.34825 | 0.27988 | 0.00065 | 0.20145 | 2 | 2 |
| crossed | assignment | 8 | 8 | 0 | 0.20124 | 0.54663 | 0.00117 | 0.42581 | 2 | 2 |
| crossed | para | 8 | 8 | 3 | 0.00000 | 0.00000 | 0.00005 | 0.05717 | — | 2 |
| crossed | focus | 12 | 12 | 0 | 0.19961 | 0.27691 | 0.00117 | 0.18246 | 0 | 0 |
| crossed | joint | 8 | 8 | 0 | 0.19075 | 0.27691 | 0.00052 | 0.19158 | 0 | 0 |

| Arm | Paraphrase closer than assignment /8 | Available /8 |
|---|---|---|
| stock | 0 | 3 |
| query | 4 | 8 |
| bound | 8 | 8 |
| crossed | 7 | 8 |

### Constructed worlds on actual activity

Each cell uses 96 correlated, offline lookups. The four numbers are correct / wrong / weak or ambiguous / unavailable. Base is the reference self-read. Para changes clause order. Swap exchanges the properties while retaining entity identity.

| Arm | Layer | Base | Para | Swap | Base tensor gap (median) | Zero / observed triples |
|---|---|---|---|---|---|---|
| stock | raw_prompt | 16/0/80/0 | 16/0/80/0 | 8/0/88/0 | 0.00340 | 0/4 |
| stock | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| stock | decoder_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| stock | l5 | 0/0/96/0 | 0/0/8/88 | 0/0/72/24 | 0.00000 | 4/4 |
| stock | decoder_read | 0/0/96/0 | 0/0/8/88 | 0/0/72/24 | 0.00000 | 4/4 |
| query | raw_prompt | 16/0/80/0 | 16/0/80/0 | 8/0/88/0 | 0.00340 | 0/4 |
| query | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| query | decoder_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00037 | 0/4 |
| query | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 3/4 |
| query | decoder_read | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00002 | 0/4 |
| bound | raw_prompt | 16/0/80/0 | 16/0/80/0 | 8/0/88/0 | 0.00340 | 0/4 |
| bound | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| bound | decoder_query | 48/0/48/0 | 20/0/76/0 | 32/0/64/0 | 0.00644 | 0/4 |
| bound | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| bound | decoder_read | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00055 | 0/4 |
| crossed | raw_prompt | 16/0/80/0 | 16/0/80/0 | 8/0/88/0 | 0.00340 | 0/4 |
| crossed | prepared_query | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| crossed | decoder_query | 0/0/96/0 | 4/0/92/0 | 0/0/96/0 | 0.00086 | 0/4 |
| crossed | l5 | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00000 | 4/4 |
| crossed | decoder_read | 0/0/96/0 | 0/0/96/0 | 0/0/96/0 | 0.00055 | 0/4 |

### Free responses

The ledger contains the complete escaped output, decision IDs, eventless counts, ranks, margins, control outputs and physical ticks. The table shows the emitted content with the EOS marker removed for readability. An asterisk marks exact + EOS. Empty output is ∅.

| Case | Target | stock | query | bound | crossed |
|---|---|---|---|---|---|
| objects.base.0 | black | `white` | `white` | `white` | `white` |
| objects.base.1 | white | `white` * | `white` * | `white` * | `white` * |
| objects.swap.0 | white | ∅ | `black` | `black` | `black` |
| objects.swap.1 | black | ∅ | `black` * | `black` * | `black` * |
| objects.para.0 | black | `white` | `white` | `white` | `white` |
| objects.para.1 | white | `white` * | `white` * | `white` * | `white` * |
| names.base.0 | black | `white` | `white` | `white` | `white` |
| names.base.1 | white | `white` * | `white` * | `white` * | `white` * |
| names.swap.0 | white | ∅ | `black` | `black` | `black` |
| names.swap.1 | black | ∅ | `black` * | `black` * | `black` * |
| names.para.0 | black | `white` | `white` | `white` | `white` |
| names.para.1 | white | ∅ | `black` | `black` | `black` |
| new_objects.base.0 | black | `black` * | `black` * | `black` * | `black` * |
| new_objects.base.1 | white | `black` | `black` | `black` | `black` |
| new_objects.swap.0 | white | `black` | `black` | `black` | `black` |
| new_objects.swap.1 | black | `black` * | `black` * | `black` * | `black` * |
| new_objects.para.0 | black | `black` * | `black` * | `black` * | `black` * |
| new_objects.para.1 | white | `black` | `black` | `black` | `black` |
| new_names.base.0 | black | `black` * | `black` * | `black` * | `white` |
| new_names.base.1 | white | `black` | `black` | `white` * | `black` |
| new_names.swap.0 | white | `black` | `black` | `white` * | `black` |
| new_names.swap.1 | black | ∅ | `black` * | `black` * | `black` * |
| new_names.para.0 | black | `black` * | `black` * | `black` * | `white` |
| new_names.para.1 | white | `black` | `black` | `white` * | `black` |
