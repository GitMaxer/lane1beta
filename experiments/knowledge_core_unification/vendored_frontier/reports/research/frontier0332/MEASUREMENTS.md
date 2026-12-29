# Frontier 03.3.2 · Measured panels

[Fixed design](README.md) · [Methods](METHODS.md)

Generated from the four native receipts. Each seed has 240 free responses, 24 lexical controls and 10 repeat checks. Individual ledgers contain JSON-escaped free text and decision IDs. No rank or margin is imputed on an absent first event.

## Seed 1885

[All outputs and decision IDs](decisions-1885.csv)

Lexical controls out of eight. Fresh 0, post-training 8, factor inactive 8. A qualified = True. All checks passed = True.

| A wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 22 | 24 |
| 3 | 12 | 120 | 23 | 24 |

### Free answers

Exact includes EOS. Events, absent decisions, correct key rows and ticks refer to the 36 primary prompts. Stock bypasses routing. Query logs addresses without using them. The two stress columns count familiar and red targets in the same 12 prompts.

| Arm | Original /24 | Transfer /12 | Primary /36 | Familiar /6 | Red /6 | First events /36 | Absent decisions | Correct key /36 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 12 | 6 | 18 | 6 | 0 | 36 | 0 | — | 396 |
| query | 14 | 7 | 21 | 6 | 0 | 36 | 0 | 36 | 396 |
| bound | 21 | 10 | 31 | 6 | 0 | 36 | 0 | 36 | 395 |
| factor | 24 | 12 | 36 | 6 | 0 | 36 | 0 | 36 | 390 |
| reversed | 0 | 0 | 0 | 6 | 0 | 36 | 0 | 36 | 392 |

All family counts below are exact out of six.

| Family | stock | query | bound | factor | reversed |
|---|---|---|---|---|---|
| objects | 3 | 4 | 6 | 6 | 0 |
| names | 3 | 4 | 6 | 6 | 0 |
| new_objects | 3 | 3 | 5 | 6 | 0 |
| new_names | 3 | 3 | 4 | 6 | 0 |
| transfer_objects | 3 | 3 | 6 | 6 | 0 |
| transfer_names | 3 | 4 | 4 | 6 | 0 |
| red_objects | 3 | 3 | 3 | 3 | 3 |
| red_names | 3 | 3 | 3 | 3 | 3 |

### Paired primary differences

Factor compared to each control. Margin changes use only prompts where both first decisions had a physical event. Decisions with missing events remain in the exact totals.

| Control | Gains | Losses | Joint events /36 | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 18 | 0 | 36 | 34 | 2 | 0.66186 |
| query | 15 | 0 | 36 | 36 | 0 | 0.89662 |
| bound | 5 | 0 | 36 | 34 | 2 | 0.09831 |
| reversed | 36 | 0 | 36 | 36 | 0 | 1.98577 |

- Versus stock. Gained objects.base.1, objects.swap.0, objects.para.1, names.base.1, names.swap.0, names.para.1, new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.1, new_names.swap.0, new_names.para.1, transfer_objects.base.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_names.base.0, transfer_names.swap.1, transfer_names.para.0. Lost none.
- Versus query. Gained objects.swap.0, objects.swap.1, names.swap.0, names.swap.1, new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.0, new_names.swap.1, new_names.para.0, transfer_objects.base.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_names.base.0, transfer_names.para.0. Lost none.
- Versus bound. Gained new_objects.swap.0, new_names.base.0, new_names.para.0, transfer_names.base.0, transfer_names.para.0. Lost none.
- Versus reversed. Gained objects.base.0, objects.base.1, objects.swap.0, objects.swap.1, objects.para.0, objects.para.1, names.base.0, names.base.1, names.swap.0, names.swap.1, names.para.0, names.para.1, new_objects.base.0, new_objects.base.1, new_objects.swap.0, new_objects.swap.1, new_objects.para.0, new_objects.para.1, new_names.base.0, new_names.base.1, new_names.swap.0, new_names.swap.1, new_names.para.0, new_names.para.1, transfer_objects.base.0, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_objects.para.1, transfer_names.base.0, transfer_names.base.1, transfer_names.swap.0, transfer_names.swap.1, transfer_names.para.0, transfer_names.para.1. Lost none.

### Geometry on six primary families

Nearest base neighbor after exchange, counted as identity / attribute / tie / unavailable out of 12. Directional cosines show the median and available families out of six. Final columns are median cosine distances over observed pairs with support. Explicit slots are input controls. None of their lookups enter generation.

| Arm | Layer | Nearest | Identity axis | Property axis | Change entity | Change property | Reorder |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 12/0/0/0 | 0.98648 (6/6) | -0.17519 (6/6) | 0.07551 (12/12) | 0.00079 (12/12) | 0.00078 (12/12) |
| stock | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.15835 (12/12) | 0.15835 (12/12) | 0.15835 (12/12) |
| stock | decoder_query | 0/0/12/0 | — (0/6) | — (0/6) | 0.00000 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| stock | presented_mesh_input | 0/0/12/0 | — (0/6) | — (0/6) | 0.00000 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| stock | l5 | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.01949 (12/12) | 0.01949 (12/12) | 0.00975 (12/12) |
| stock | decoder_read | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.00048 (12/12) | 0.00048 (12/12) | 0.00048 (12/12) |
| query | raw_prompt | 12/0/0/0 | 0.98648 (6/6) | -0.17519 (6/6) | 0.07551 (12/12) | 0.00079 (12/12) | 0.00078 (12/12) |
| query | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.15835 (12/12) | 0.15835 (12/12) | 0.15835 (12/12) |
| query | decoder_query | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 0.00916 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| query | presented_mesh_input | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 0.04358 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| query | l5 | 8/4/0/0 | -0.26899 (6/6) | -1.00000 (6/6) | 0.01948 (12/12) | 0.01947 (12/12) | 0.00973 (12/12) |
| query | decoder_read | 12/0/0/0 | 0.90289 (6/6) | -0.94030 (6/6) | 0.02160 (12/12) | 0.00049 (12/12) | 0.00049 (12/12) |
| bound | raw_prompt | 12/0/0/0 | 0.98648 (6/6) | -0.17519 (6/6) | 0.07551 (12/12) | 0.00079 (12/12) | 0.00078 (12/12) |
| bound | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.15835 (12/12) | 0.15835 (12/12) | 0.15835 (12/12) |
| bound | decoder_query | 12/0/0/0 | 0.99978 (6/6) | 0.99951 (6/6) | 0.04722 (12/12) | 0.01554 (12/12) | 0.00000 (12/12) |
| bound | presented_mesh_input | 0/12/0/0 | 0.80213 (6/6) | 0.97911 (6/6) | 0.01180 (12/12) | 0.09573 (12/12) | 0.00000 (12/12) |
| bound | l5 | 6/6/0/0 | -0.98894 (6/6) | -0.83902 (6/6) | 0.01950 (12/12) | 0.01948 (12/12) | 0.00971 (12/12) |
| bound | decoder_read | 0/12/0/0 | 0.65295 (6/6) | 0.95479 (6/6) | 0.00655 (12/12) | 0.04766 (12/12) | 0.00049 (12/12) |
| factor | raw_prompt | 12/0/0/0 | 0.98648 (6/6) | -0.17519 (6/6) | 0.07551 (12/12) | 0.00079 (12/12) | 0.00078 (12/12) |
| factor | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.15835 (12/12) | 0.15835 (12/12) | 0.15835 (12/12) |
| factor | decoder_query | 1/11/0/0 | 0.99851 (6/6) | 0.99961 (6/6) | 0.00944 (12/12) | 0.03501 (12/12) | 0.00000 (12/12) |
| factor | presented_mesh_input | 0/12/0/0 | 0.55416 (6/6) | 0.99189 (6/6) | 0.00374 (12/12) | 0.13282 (12/12) | 0.00000 (12/12) |
| factor | l5 | 6/6/0/0 | -0.42886 (6/6) | -0.59806 (6/6) | 0.01950 (12/12) | 0.01949 (12/12) | 0.00973 (12/12) |
| factor | decoder_read | 0/12/0/0 | 0.12926 (6/6) | 0.97423 (6/6) | 0.00247 (12/12) | 0.06172 (12/12) | 0.00049 (12/12) |
| factor | identity | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 0.95057 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| factor | clause | 2/10/0/0 | 0.98988 (6/6) | 0.99512 (6/6) | 0.22680 (12/12) | 0.28963 (12/12) | 0.00000 (12/12) |
| factor | value | 0/12/0/0 | — (0/6) | 1.00000 (6/6) | 0.00000 (12/12) | 0.31363 (12/12) | 0.00000 (12/12) |
| reversed | raw_prompt | 12/0/0/0 | 0.98648 (6/6) | -0.17519 (6/6) | 0.07551 (12/12) | 0.00079 (12/12) | 0.00078 (12/12) |
| reversed | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.15835 (12/12) | 0.15835 (12/12) | 0.15835 (12/12) |
| reversed | decoder_query | 0/12/0/0 | 0.99997 (6/6) | 0.99998 (6/6) | 0.00878 (12/12) | 0.03502 (12/12) | 0.00000 (12/12) |
| reversed | presented_mesh_input | 0/12/0/0 | 0.52096 (6/6) | 0.99107 (6/6) | 0.00294 (12/12) | 0.13015 (12/12) | 0.00000 (12/12) |
| reversed | l5 | 6/6/0/0 | -0.99984 (6/6) | -0.76911 (6/6) | 0.01949 (12/12) | 0.01949 (12/12) | 0.00975 (12/12) |
| reversed | decoder_read | 0/12/0/0 | 0.27210 (6/6) | 0.97412 (6/6) | 0.00212 (12/12) | 0.06168 (12/12) | 0.00049 (12/12) |

### Factorial decomposition on primary prompts

Sum of centered squared norms over complete families, then the fractions due to entity, property and interaction. Alignment is the median absolute cosine of the main effects over families with both axes defined. See methods for the scene-level confound in the interaction term.

| Arm | Layer | Families | Energy | Entity | Property | Interaction | Alignment |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 6/6 | 0.22165 | 0.98900 | 0.00408 | 0.00692 | 0.09205 (6/6) |
| stock | prepared_query | 6/6 | 0.78717 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | decoder_query | 6/6 | 0.078463 | 0.33333 | 0.33333 | 0.33333 | 1.00000 (1/6) |
| stock | presented_mesh_input | 6/6 | 0.01959 | 0.33333 | 0.33333 | 0.33333 | 1.00000 (1/6) |
| stock | l5 | 6/6 | 0.036556 | 0.06669 | 0.06669 | 0.86661 | 1.00000 (1/6) |
| stock | decoder_read | 6/6 | 0.010987 | 0.28274 | 0.28274 | 0.43451 | 1.00000 (1/6) |
| query | raw_prompt | 6/6 | 0.22165 | 0.98900 | 0.00408 | 0.00692 | 0.09205 (6/6) |
| query | prepared_query | 6/6 | 0.78717 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| query | decoder_query | 6/6 | 0.10321 | 0.57254 | 0.21373 | 0.21373 | 0.92485 (1/6) |
| query | presented_mesh_input | 6/6 | 0.10269 | 0.84847 | 0.07577 | 0.07577 | 0.93229 (1/6) |
| query | l5 | 6/6 | 0.03659 | 0.06687 | 0.06678 | 0.86635 | 0.66080 (6/6) |
| query | decoder_read | 6/6 | 0.049149 | 0.81525 | 0.07499 | 0.10975 | 0.10728 (6/6) |
| bound | raw_prompt | 6/6 | 0.22165 | 0.98900 | 0.00408 | 0.00692 | 0.09205 (6/6) |
| bound | prepared_query | 6/6 | 0.78717 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| bound | decoder_query | 6/6 | 0.26782 | 0.65022 | 0.26728 | 0.08250 | 0.10267 (6/6) |
| bound | presented_mesh_input | 6/6 | 0.35057 | 0.12692 | 0.84198 | 0.03110 | 0.48280 (6/6) |
| bound | l5 | 6/6 | 0.038514 | 0.07995 | 0.08000 | 0.84005 | 0.89189 (6/6) |
| bound | decoder_read | 6/6 | 0.16898 | 0.13019 | 0.82791 | 0.04191 | 0.43163 (6/6) |
| factor | raw_prompt | 6/6 | 0.22165 | 0.98900 | 0.00408 | 0.00692 | 0.09205 (6/6) |
| factor | prepared_query | 6/6 | 0.78717 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| factor | decoder_query | 6/6 | 0.19536 | 0.30654 | 0.57776 | 0.11570 | 0.20163 (6/6) |
| factor | presented_mesh_input | 6/6 | 0.45541 | 0.03099 | 0.95357 | 0.01545 | 0.46473 (6/6) |
| factor | l5 | 6/6 | 0.043053 | 0.08547 | 0.14041 | 0.77412 | 0.96152 (6/6) |
| factor | decoder_read | 6/6 | 0.21992 | 0.03678 | 0.93644 | 0.02678 | 0.39376 (6/6) |
| factor | identity | 6/6 | 2.9775 | 1.00000 | 0.00000 | 0.00000 | — (0/6) |
| factor | clause | 6/6 | 1.6511 | 0.43376 | 0.56345 | 0.00279 | 0.10220 (6/6) |
| factor | value | 6/6 | 1.0605 | 0.00000 | 1.00000 | 0.00000 | — (0/6) |
| reversed | raw_prompt | 6/6 | 0.22165 | 0.98900 | 0.00408 | 0.00692 | 0.09205 (6/6) |
| reversed | prepared_query | 6/6 | 0.78717 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| reversed | decoder_query | 6/6 | 0.19668 | 0.28916 | 0.60460 | 0.10623 | 0.03320 (6/6) |
| reversed | presented_mesh_input | 6/6 | 0.45487 | 0.02408 | 0.96362 | 0.01230 | 0.33969 (6/6) |
| reversed | l5 | 6/6 | 0.041148 | 0.07398 | 0.13147 | 0.79455 | 0.98384 (6/6) |
| reversed | decoder_read | 6/6 | 0.22419 | 0.02826 | 0.95110 | 0.02064 | 0.35559 (6/6) |

### Three-role diagnostic on the four original families

Each cell reports aligned / both flipped / wrong / ambiguous / weak / missing out of 96 correlated lookups. The first two bins together are the 03.3.1 definition of correct completion. Only aligned requires both known references to be correct. The floor is 0.50 and the required gap exceeds 0.05.

| Arm | Layer | Base | Order | Swap |
|---|---|---|---|---|
| stock | raw_prompt | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 16/0/0/80/0/0 |
| stock | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | raw_prompt | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 16/0/0/80/0/0 |
| query | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | raw_prompt | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 16/0/0/80/0/0 |
| bound | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | decoder_query | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/0/0/96/0/0 |
| bound | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/64/0/32/0/0 |
| bound | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | decoder_read | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 0/4/0/92/0/0 |
| factor | raw_prompt | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 16/0/0/80/0/0 |
| factor | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | decoder_query | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 0/0/0/96/0/0 |
| factor | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| factor | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | decoder_read | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/32/0/64/0/0 |
| factor | identity | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 96/0/0/0/0/0 |
| factor | clause | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/16/32/48/0/0 |
| factor | value | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| reversed | raw_prompt | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 16/0/0/80/0/0 |
| reversed | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| reversed | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | decoder_read | 48/0/0/48/0/0 | 48/0/0/48/0/0 | 0/52/0/44/0/0 |

## Seed 1886

[All outputs and decision IDs](decisions-1886.csv)

Lexical controls out of eight. Fresh 0, post-training 2, factor inactive 2. A qualified = False. All checks passed = False.

| A wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 21 | 24 |
| 3 | 12 | 120 | 23 | 24 |

### Free answers

Exact includes EOS. Events, absent decisions, correct key rows and ticks refer to the 36 primary prompts. Stock bypasses routing. Query logs addresses without using them. The two stress columns count familiar and red targets in the same 12 prompts.

| Arm | Original /24 | Transfer /12 | Primary /36 | Familiar /6 | Red /6 | First events /36 | Absent decisions | Correct key /36 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 8 | 6 | 14 | 1 | 0 | 30 | 6 | — | 342 |
| query | 11 | 6 | 17 | 5 | 0 | 36 | 0 | 36 | 363 |
| bound | 14 | 9 | 23 | 6 | 0 | 36 | 0 | 36 | 364 |
| factor | 17 | 9 | 26 | 6 | 0 | 36 | 0 | 36 | 364 |
| reversed | 6 | 1 | 7 | 5 | 0 | 36 | 0 | 36 | 363 |

All family counts below are exact out of six.

| Family | stock | query | bound | factor | reversed |
|---|---|---|---|---|---|
| objects | 2 | 3 | 3 | 3 | 3 |
| names | 1 | 2 | 2 | 2 | 2 |
| new_objects | 3 | 3 | 3 | 6 | 0 |
| new_names | 2 | 3 | 6 | 6 | 1 |
| transfer_objects | 3 | 3 | 6 | 6 | 0 |
| transfer_names | 3 | 3 | 3 | 3 | 1 |
| red_objects | 1 | 2 | 3 | 3 | 2 |
| red_names | 0 | 3 | 3 | 3 | 3 |

### Paired primary differences

Factor compared to each control. Margin changes use only prompts where both first decisions had a physical event. Decisions with missing events remain in the exact totals.

| Control | Gains | Losses | Joint events /36 | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 12 | 0 | 30 | 24 | 6 | 0.34267 |
| query | 9 | 0 | 36 | 30 | 6 | 0.33006 |
| bound | 3 | 0 | 36 | 31 | 5 | 0.05331 |
| reversed | 19 | 0 | 36 | 36 | 0 | 1.09017 |

- Versus stock. Gained objects.swap.1, names.swap.1, new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.1, new_names.swap.0, new_names.swap.1, new_names.para.1, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.para.1. Lost none.
- Versus query. Gained new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.1, new_names.swap.0, new_names.para.1, transfer_objects.base.0, transfer_objects.swap.1, transfer_objects.para.0. Lost none.
- Versus bound. Gained new_objects.base.1, new_objects.swap.0, new_objects.para.1. Lost none.
- Versus reversed. Gained new_objects.base.0, new_objects.base.1, new_objects.swap.0, new_objects.swap.1, new_objects.para.0, new_objects.para.1, new_names.base.0, new_names.base.1, new_names.swap.0, new_names.para.0, new_names.para.1, transfer_objects.base.0, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_objects.para.1, transfer_names.base.1, transfer_names.para.1. Lost none.

### Geometry on six primary families

Nearest base neighbor after exchange, counted as identity / attribute / tie / unavailable out of 12. Directional cosines show the median and available families out of six. Final columns are median cosine distances over observed pairs with support. Explicit slots are input controls. None of their lookups enter generation.

| Arm | Layer | Nearest | Identity axis | Property axis | Change entity | Change property | Reorder |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 12/0/0/0 | 0.98371 (6/6) | -0.16652 (6/6) | 0.06311 (12/12) | 0.00077 (12/12) | 0.00081 (12/12) |
| stock | prepared_query | 0/0/12/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.13711 (12/12) | 0.13711 (12/12) | 0.43335 (12/12) |
| stock | decoder_query | 0/0/12/0 | -1.00000 (3/6) | -1.00000 (3/6) | 0.09062 (12/12) | 0.09062 (12/12) | 0.00000 (12/12) |
| stock | presented_mesh_input | 0/0/12/0 | -1.00000 (3/6) | -1.00000 (3/6) | 0.17645 (12/12) | 0.17645 (12/12) | 0.00000 (12/12) |
| stock | l5 | 0/0/7/5 | -1.00000 (3/6) | -1.00000 (3/6) | 0.00000 (7/12) | 0.00000 (7/12) | 0.00000 (11/12) |
| stock | decoder_read | 0/0/7/5 | -1.00000 (3/6) | -1.00000 (3/6) | 0.00159 (7/12) | 0.00159 (7/12) | 0.00159 (11/12) |
| query | raw_prompt | 12/0/0/0 | 0.98371 (6/6) | -0.16652 (6/6) | 0.06311 (12/12) | 0.00077 (12/12) | 0.00081 (12/12) |
| query | prepared_query | 0/0/12/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.13711 (12/12) | 0.13711 (12/12) | 0.43335 (12/12) |
| query | decoder_query | 12/0/0/0 | -0.23120 (6/6) | -1.00000 (3/6) | 0.07713 (12/12) | 0.06964 (12/12) | 0.00000 (12/12) |
| query | presented_mesh_input | 10/2/0/0 | -0.28067 (6/6) | -0.99684 (3/6) | 0.15356 (12/12) | 0.14134 (12/12) | 0.00000 (12/12) |
| query | l5 | 6/2/4/0 | 0.42293 (4/6) | -0.99733 (4/6) | 0.00000 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| query | decoder_read | 8/4/0/0 | -0.45572 (6/6) | -0.99563 (6/6) | 0.10340 (12/12) | 0.10485 (12/12) | 0.00159 (12/12) |
| bound | raw_prompt | 12/0/0/0 | 0.98371 (6/6) | -0.16652 (6/6) | 0.06311 (12/12) | 0.00077 (12/12) | 0.00081 (12/12) |
| bound | prepared_query | 0/0/12/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.13711 (12/12) | 0.13711 (12/12) | 0.43335 (12/12) |
| bound | decoder_query | 9/3/0/0 | 0.16565 (6/6) | -0.19390 (6/6) | 0.10242 (12/12) | 0.02045 (12/12) | 0.00000 (12/12) |
| bound | presented_mesh_input | 3/9/0/0 | -0.36179 (6/6) | -0.03422 (6/6) | 0.10800 (12/12) | 0.13258 (12/12) | 0.00000 (12/12) |
| bound | l5 | 3/6/3/0 | 0.41385 (4/6) | 0.42641 (4/6) | 0.00000 (12/12) | 0.00148 (12/12) | 0.00000 (12/12) |
| bound | decoder_read | 3/9/0/0 | -0.42655 (6/6) | -0.12127 (6/6) | 0.09128 (12/12) | 0.09460 (12/12) | 0.00164 (12/12) |
| factor | raw_prompt | 12/0/0/0 | 0.98371 (6/6) | -0.16652 (6/6) | 0.06311 (12/12) | 0.00077 (12/12) | 0.00081 (12/12) |
| factor | prepared_query | 0/0/12/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.13711 (12/12) | 0.13711 (12/12) | 0.43335 (12/12) |
| factor | decoder_query | 3/9/0/0 | -0.22114 (6/6) | -0.10541 (6/6) | 0.07287 (12/12) | 0.04245 (12/12) | 0.00000 (12/12) |
| factor | presented_mesh_input | 3/9/0/0 | -0.42132 (6/6) | -0.01547 (6/6) | 0.11666 (12/12) | 0.18675 (12/12) | 0.00000 (12/12) |
| factor | l5 | 2/6/4/0 | 0.56578 (4/6) | 0.42691 (4/6) | 0.00000 (12/12) | 0.00149 (12/12) | 0.00000 (12/12) |
| factor | decoder_read | 3/9/0/0 | -0.50835 (6/6) | -0.05624 (6/6) | 0.09466 (12/12) | 0.10164 (12/12) | 0.00161 (12/12) |
| factor | identity | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 0.91638 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| factor | clause | 3/9/0/0 | 0.99620 (6/6) | 0.99740 (6/6) | 0.23422 (12/12) | 0.28503 (12/12) | 0.00000 (12/12) |
| factor | value | 0/12/0/0 | — (0/6) | 1.00000 (6/6) | 0.00000 (12/12) | 0.34196 (12/12) | 0.00000 (12/12) |
| reversed | raw_prompt | 12/0/0/0 | 0.98371 (6/6) | -0.16652 (6/6) | 0.06311 (12/12) | 0.00077 (12/12) | 0.00081 (12/12) |
| reversed | prepared_query | 0/0/12/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.13711 (12/12) | 0.13711 (12/12) | 0.43335 (12/12) |
| reversed | decoder_query | 3/9/0/0 | -0.21709 (6/6) | -0.15653 (6/6) | 0.07557 (12/12) | 0.04246 (12/12) | 0.00000 (12/12) |
| reversed | presented_mesh_input | 5/7/0/0 | -0.24235 (6/6) | -0.00376 (6/6) | 0.07045 (12/12) | 0.15997 (12/12) | 0.00000 (12/12) |
| reversed | l5 | 2/6/4/0 | -0.33911 (4/6) | 0.56153 (4/6) | 0.00000 (12/12) | 0.00148 (12/12) | 0.00000 (12/12) |
| reversed | decoder_read | 4/8/0/0 | -0.49755 (6/6) | -0.15851 (6/6) | 0.06931 (12/12) | 0.09196 (12/12) | 0.00166 (12/12) |

### Factorial decomposition on primary prompts

Sum of centered squared norms over complete families, then the fractions due to entity, property and interaction. Alignment is the median absolute cosine of the main effects over families with both axes defined. See methods for the scene-level confound in the interaction term.

| Arm | Layer | Families | Energy | Entity | Property | Interaction | Alignment |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 6/6 | 0.18043 | 0.98716 | 0.00521 | 0.00763 | 0.07280 (6/6) |
| stock | prepared_query | 6/6 | 0.82882 | 0.01367 | 0.01367 | 0.97266 | 1.00000 (1/6) |
| stock | decoder_query | 6/6 | 0.23215 | 0.06785 | 0.06785 | 0.86430 | 1.00000 (1/6) |
| stock | presented_mesh_input | 6/6 | 0.47458 | 0.01400 | 0.01400 | 0.97201 | 1.00000 (1/6) |
| stock | l5 | 3/6 | 0.13426 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | decoder_read | 3/6 | 0.10459 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| query | raw_prompt | 6/6 | 0.18043 | 0.98716 | 0.00521 | 0.00763 | 0.07280 (6/6) |
| query | prepared_query | 6/6 | 0.82882 | 0.01367 | 0.01367 | 0.97266 | 1.00000 (1/6) |
| query | decoder_query | 6/6 | 0.21449 | 0.21012 | 0.05616 | 0.73372 | 0.01498 (4/6) |
| query | presented_mesh_input | 6/6 | 0.46687 | 0.06032 | 0.00636 | 0.93332 | 0.19233 (4/6) |
| query | l5 | 6/6 | 0.23647 | 0.14817 | 0.14198 | 0.70985 | 0.99998 (4/6) |
| query | decoder_read | 6/6 | 0.30561 | 0.04940 | 0.01424 | 0.93637 | 0.20994 (6/6) |
| bound | raw_prompt | 6/6 | 0.18043 | 0.98716 | 0.00521 | 0.00763 | 0.07280 (6/6) |
| bound | prepared_query | 6/6 | 0.82882 | 0.01367 | 0.01367 | 0.97266 | 1.00000 (1/6) |
| bound | decoder_query | 6/6 | 0.37979 | 0.43265 | 0.16281 | 0.40454 | 0.08423 (6/6) |
| bound | presented_mesh_input | 6/6 | 0.54543 | 0.10496 | 0.26939 | 0.62565 | 0.67416 (6/6) |
| bound | l5 | 6/6 | 0.24829 | 0.15116 | 0.15696 | 0.69188 | 0.99999 (5/6) |
| bound | decoder_read | 6/6 | 0.34279 | 0.09417 | 0.21399 | 0.69183 | 0.50792 (6/6) |
| factor | raw_prompt | 6/6 | 0.18043 | 0.98716 | 0.00521 | 0.00763 | 0.07280 (6/6) |
| factor | prepared_query | 6/6 | 0.82882 | 0.01367 | 0.01367 | 0.97266 | 1.00000 (1/6) |
| factor | decoder_query | 6/6 | 0.30902 | 0.14907 | 0.34813 | 0.50281 | 0.14974 (6/6) |
| factor | presented_mesh_input | 6/6 | 0.64737 | 0.04425 | 0.40947 | 0.54629 | 0.74769 (6/6) |
| factor | l5 | 6/6 | 0.24832 | 0.15117 | 0.15700 | 0.69183 | 0.99999 (5/6) |
| factor | decoder_read | 6/6 | 0.39347 | 0.04444 | 0.34100 | 0.61457 | 0.57056 (6/6) |
| factor | identity | 6/6 | 2.7743 | 1.00000 | 0.00000 | 0.00000 | — (0/6) |
| factor | clause | 6/6 | 1.7186 | 0.46344 | 0.53515 | 0.00141 | 0.06428 (6/6) |
| factor | value | 6/6 | 1.0612 | 0.00000 | 1.00000 | 0.00000 | — (0/6) |
| reversed | raw_prompt | 6/6 | 0.18043 | 0.98716 | 0.00521 | 0.00763 | 0.07280 (6/6) |
| reversed | prepared_query | 6/6 | 0.82882 | 0.01367 | 0.01367 | 0.97266 | 1.00000 (1/6) |
| reversed | decoder_query | 6/6 | 0.30585 | 0.15025 | 0.34202 | 0.50773 | 0.04861 (6/6) |
| reversed | presented_mesh_input | 6/6 | 0.61376 | 0.09837 | 0.40212 | 0.49951 | 0.78387 (6/6) |
| reversed | l5 | 6/6 | 0.24949 | 0.15151 | 0.15830 | 0.69019 | 0.99977 (5/6) |
| reversed | decoder_read | 6/6 | 0.37117 | 0.08523 | 0.33097 | 0.58380 | 0.47899 (6/6) |

### Three-role diagnostic on the four original families

Each cell reports aligned / both flipped / wrong / ambiguous / weak / missing out of 96 correlated lookups. The first two bins together are the 03.3.1 definition of correct completion. Only aligned requires both known references to be correct. The floor is 0.50 and the required gap exceeds 0.05.

| Arm | Layer | Base | Order | Swap |
|---|---|---|---|---|
| stock | raw_prompt | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 16/0/0/80/0/0 |
| stock | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/32/64/0 |
| stock | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | l5 | 0/0/0/96/0/0 | 0/0/0/72/0/24 | 0/0/0/8/0/88 |
| stock | decoder_read | 0/0/0/96/0/0 | 0/0/0/72/0/24 | 0/0/0/8/0/88 |
| query | raw_prompt | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 16/0/0/80/0/0 |
| query | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/32/64/0 |
| query | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | raw_prompt | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 16/0/0/80/0/0 |
| bound | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/32/64/0 |
| bound | decoder_query | 48/0/0/48/0/0 | 32/0/0/64/0/0 | 20/0/0/76/0/0 |
| bound | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/4/92/0/0 |
| bound | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | raw_prompt | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 16/0/0/80/0/0 |
| factor | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/32/64/0 |
| factor | decoder_query | 0/0/0/96/0/0 | 0/0/8/88/0/0 | 4/4/0/88/0/0 |
| factor | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/12/16/68/0/0 |
| factor | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | identity | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 96/0/0/0/0/0 |
| factor | clause | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/36/40/20/0/0 |
| factor | value | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| reversed | raw_prompt | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 16/0/0/80/0/0 |
| reversed | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/32/64/0 |
| reversed | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 4/4/0/88/0/0 |
| reversed | presented_mesh_input | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 0/4/4/88/0/0 |
| reversed | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | decoder_read | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 0/4/0/92/0/0 |

## Seed 1887

[All outputs and decision IDs](decisions-1887.csv)

Lexical controls out of eight. Fresh 0, post-training 8, factor inactive 8. A qualified = True. All checks passed = True.

| A wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 24 | 24 |
| 3 | 12 | 120 | 23 | 24 |

### Free answers

Exact includes EOS. Events, absent decisions, correct key rows and ticks refer to the 36 primary prompts. Stock bypasses routing. Query logs addresses without using them. The two stress columns count familiar and red targets in the same 12 prompts.

| Arm | Original /24 | Transfer /12 | Primary /36 | Familiar /6 | Red /6 | First events /36 | Absent decisions | Correct key /36 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 12 | 6 | 18 | 5 | 0 | 36 | 0 | — | 396 |
| query | 12 | 6 | 18 | 5 | 0 | 36 | 0 | 36 | 404 |
| bound | 21 | 11 | 32 | 5 | 0 | 36 | 0 | 36 | 428 |
| factor | 24 | 12 | 36 | 5 | 0 | 36 | 0 | 36 | 409 |
| reversed | 0 | 0 | 0 | 5 | 0 | 36 | 0 | 36 | 415 |

All family counts below are exact out of six.

| Family | stock | query | bound | factor | reversed |
|---|---|---|---|---|---|
| objects | 3 | 3 | 5 | 6 | 0 |
| names | 3 | 3 | 5 | 6 | 0 |
| new_objects | 3 | 3 | 5 | 6 | 0 |
| new_names | 3 | 3 | 6 | 6 | 0 |
| transfer_objects | 3 | 3 | 6 | 6 | 0 |
| transfer_names | 3 | 3 | 5 | 6 | 0 |
| red_objects | 2 | 2 | 2 | 2 | 2 |
| red_names | 3 | 3 | 3 | 3 | 3 |

### Paired primary differences

Factor compared to each control. Margin changes use only prompts where both first decisions had a physical event. Decisions with missing events remain in the exact totals.

| Control | Gains | Losses | Joint events /36 | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 18 | 0 | 36 | 34 | 2 | 0.82696 |
| query | 18 | 0 | 36 | 35 | 1 | 0.71325 |
| bound | 4 | 0 | 36 | 36 | 0 | 0.16196 |
| reversed | 36 | 0 | 36 | 36 | 0 | 2.08274 |

- Versus stock. Gained objects.base.1, objects.swap.0, objects.para.1, names.base.1, names.swap.0, names.para.1, new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.1, new_names.swap.0, new_names.para.1, transfer_objects.base.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_names.base.0, transfer_names.swap.1, transfer_names.para.0. Lost none.
- Versus query. Gained objects.base.1, objects.swap.0, objects.para.1, names.base.1, names.swap.0, names.para.1, new_objects.base.1, new_objects.swap.0, new_objects.para.1, new_names.base.1, new_names.swap.0, new_names.para.1, transfer_objects.base.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_names.base.0, transfer_names.swap.0, transfer_names.swap.1. Lost none.
- Versus bound. Gained objects.swap.0, names.swap.0, new_objects.swap.0, transfer_names.base.0. Lost none.
- Versus reversed. Gained objects.base.0, objects.base.1, objects.swap.0, objects.swap.1, objects.para.0, objects.para.1, names.base.0, names.base.1, names.swap.0, names.swap.1, names.para.0, names.para.1, new_objects.base.0, new_objects.base.1, new_objects.swap.0, new_objects.swap.1, new_objects.para.0, new_objects.para.1, new_names.base.0, new_names.base.1, new_names.swap.0, new_names.swap.1, new_names.para.0, new_names.para.1, transfer_objects.base.0, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_objects.para.1, transfer_names.base.0, transfer_names.base.1, transfer_names.swap.0, transfer_names.swap.1, transfer_names.para.0, transfer_names.para.1. Lost none.

### Geometry on six primary families

Nearest base neighbor after exchange, counted as identity / attribute / tie / unavailable out of 12. Directional cosines show the median and available families out of six. Final columns are median cosine distances over observed pairs with support. Explicit slots are input controls. None of their lookups enter generation.

| Arm | Layer | Nearest | Identity axis | Property axis | Change entity | Change property | Reorder |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 12/0/0/0 | 0.98824 (6/6) | -0.18601 (6/6) | 0.06500 (12/12) | 0.00070 (12/12) | 0.00100 (12/12) |
| stock | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.51449 (12/12) | 0.51449 (12/12) | 0.22350 (12/12) |
| stock | decoder_query | 0/0/12/0 | -1.00000 (3/6) | -1.00000 (3/6) | 0.09118 (12/12) | 0.09118 (12/12) | 0.00000 (12/12) |
| stock | presented_mesh_input | 0/0/12/0 | -1.00000 (3/6) | -1.00000 (3/6) | 0.03646 (12/12) | 0.03646 (12/12) | 0.00000 (12/12) |
| stock | l5 | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.37750 (12/12) | 0.37750 (12/12) | 0.26245 (12/12) |
| stock | decoder_read | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.03052 (12/12) | 0.03052 (12/12) | 0.00384 (12/12) |
| query | raw_prompt | 12/0/0/0 | 0.98824 (6/6) | -0.18601 (6/6) | 0.06500 (12/12) | 0.00070 (12/12) | 0.00100 (12/12) |
| query | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.51449 (12/12) | 0.51449 (12/12) | 0.22350 (12/12) |
| query | decoder_query | 11/1/0/0 | 0.08554 (6/6) | -0.99966 (3/6) | 0.07952 (12/12) | 0.07297 (12/12) | 0.00000 (12/12) |
| query | presented_mesh_input | 10/2/0/0 | 0.11523 (6/6) | -0.81055 (3/6) | 0.01683 (12/12) | 0.01310 (12/12) | 0.00000 (12/12) |
| query | l5 | 5/7/0/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.30635 (12/12) | 0.30641 (12/12) | 0.26283 (12/12) |
| query | decoder_read | 10/2/0/0 | -0.61996 (6/6) | -0.95765 (6/6) | 0.01629 (12/12) | 0.01346 (12/12) | 0.00382 (12/12) |
| bound | raw_prompt | 12/0/0/0 | 0.98824 (6/6) | -0.18601 (6/6) | 0.06500 (12/12) | 0.00070 (12/12) | 0.00100 (12/12) |
| bound | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.51449 (12/12) | 0.51449 (12/12) | 0.22350 (12/12) |
| bound | decoder_query | 12/0/0/0 | 0.29739 (6/6) | 0.12306 (6/6) | 0.10992 (12/12) | 0.08665 (12/12) | 0.00000 (12/12) |
| bound | presented_mesh_input | 5/7/0/0 | 0.41965 (6/6) | 0.58177 (6/6) | 0.02468 (12/12) | 0.04554 (12/12) | 0.00000 (12/12) |
| bound | l5 | 4/8/0/0 | -0.66311 (6/6) | -0.66036 (6/6) | 0.33125 (12/12) | 0.33204 (12/12) | 0.26261 (12/12) |
| bound | decoder_read | 5/7/0/0 | 0.01141 (6/6) | 0.40146 (6/6) | 0.02180 (12/12) | 0.03413 (12/12) | 0.00386 (12/12) |
| factor | raw_prompt | 12/0/0/0 | 0.98824 (6/6) | -0.18601 (6/6) | 0.06500 (12/12) | 0.00070 (12/12) | 0.00100 (12/12) |
| factor | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.51449 (12/12) | 0.51449 (12/12) | 0.22350 (12/12) |
| factor | decoder_query | 1/11/0/0 | 0.08512 (6/6) | 0.20818 (6/6) | 0.07556 (12/12) | 0.10556 (12/12) | 0.00000 (12/12) |
| factor | presented_mesh_input | 0/12/0/0 | 0.19081 (6/6) | 0.85083 (6/6) | 0.01756 (12/12) | 0.11337 (12/12) | 0.00000 (12/12) |
| factor | l5 | 3/9/0/0 | -0.38187 (6/6) | -0.31914 (6/6) | 0.31286 (12/12) | 0.32125 (12/12) | 0.28742 (12/12) |
| factor | decoder_read | 1/11/0/0 | -0.35966 (6/6) | 0.71378 (6/6) | 0.01711 (12/12) | 0.08135 (12/12) | 0.00388 (12/12) |
| factor | identity | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 1.03628 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| factor | clause | 2/10/0/0 | 0.99166 (6/6) | 0.99664 (6/6) | 0.27095 (12/12) | 0.32362 (12/12) | 0.00000 (12/12) |
| factor | value | 0/12/0/0 | — (0/6) | 1.00000 (6/6) | 0.00000 (12/12) | 0.37551 (12/12) | 0.00000 (12/12) |
| reversed | raw_prompt | 12/0/0/0 | 0.98824 (6/6) | -0.18601 (6/6) | 0.06500 (12/12) | 0.00070 (12/12) | 0.00100 (12/12) |
| reversed | prepared_query | 0/0/12/0 | -1.00000 (6/6) | -1.00000 (6/6) | 0.51449 (12/12) | 0.51449 (12/12) | 0.22350 (12/12) |
| reversed | decoder_query | 0/12/0/0 | 0.08529 (6/6) | 0.20802 (6/6) | 0.08073 (12/12) | 0.10541 (12/12) | 0.00000 (12/12) |
| reversed | presented_mesh_input | 0/12/0/0 | -0.07538 (6/6) | 0.81928 (6/6) | 0.01744 (12/12) | 0.10916 (12/12) | 0.00000 (12/12) |
| reversed | l5 | 3/9/0/0 | -0.49543 (6/6) | -0.13722 (6/6) | 0.31792 (12/12) | 0.33763 (12/12) | 0.28744 (12/12) |
| reversed | decoder_read | 0/12/0/0 | -0.49233 (6/6) | 0.68634 (6/6) | 0.01601 (12/12) | 0.07373 (12/12) | 0.00385 (12/12) |

### Factorial decomposition on primary prompts

Sum of centered squared norms over complete families, then the fractions due to entity, property and interaction. Alignment is the median absolute cosine of the main effects over families with both axes defined. See methods for the scene-level confound in the interaction term.

| Arm | Layer | Families | Energy | Entity | Property | Interaction | Alignment |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 6/6 | 0.23751 | 0.98987 | 0.00329 | 0.00684 | 0.09880 (6/6) |
| stock | prepared_query | 6/6 | 1.5435 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | decoder_query | 6/6 | 0.27354 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | presented_mesh_input | 6/6 | 0.10939 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | l5 | 6/6 | 1.1325 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| stock | decoder_read | 6/6 | 0.09155 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| query | raw_prompt | 6/6 | 0.23751 | 0.98987 | 0.00329 | 0.00684 | 0.09880 (6/6) |
| query | prepared_query | 6/6 | 1.5435 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| query | decoder_query | 6/6 | 0.26003 | 0.13694 | 0.00012 | 0.86294 | 0.05220 (3/6) |
| query | presented_mesh_input | 6/6 | 0.070531 | 0.16894 | 0.10299 | 0.72806 | 0.44468 (3/6) |
| query | l5 | 6/6 | 1.1353 | 0.09681 | 0.09690 | 0.80628 | 0.97413 (6/6) |
| query | decoder_read | 6/6 | 0.062109 | 0.12909 | 0.08637 | 0.78454 | 0.32947 (6/6) |
| bound | raw_prompt | 6/6 | 0.23751 | 0.98987 | 0.00329 | 0.00684 | 0.09880 (6/6) |
| bound | prepared_query | 6/6 | 1.5435 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| bound | decoder_query | 6/6 | 0.42687 | 0.36388 | 0.12683 | 0.50928 | 0.08935 (6/6) |
| bound | presented_mesh_input | 6/6 | 0.2188 | 0.27604 | 0.51149 | 0.21247 | 0.59664 (6/6) |
| bound | l5 | 6/6 | 1.1896 | 0.17351 | 0.17575 | 0.65074 | 0.99921 (6/6) |
| bound | decoder_read | 6/6 | 0.1599 | 0.26179 | 0.45676 | 0.28145 | 0.56833 (6/6) |
| factor | raw_prompt | 6/6 | 0.23751 | 0.98987 | 0.00329 | 0.00684 | 0.09880 (6/6) |
| factor | prepared_query | 6/6 | 1.5435 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| factor | decoder_query | 6/6 | 0.35567 | 0.10127 | 0.27873 | 0.62000 | 0.17593 (6/6) |
| factor | presented_mesh_input | 6/6 | 0.39002 | 0.07013 | 0.80489 | 0.12497 | 0.42245 (6/6) |
| factor | l5 | 6/6 | 1.4021 | 0.16541 | 0.35870 | 0.47589 | 0.83416 (6/6) |
| factor | decoder_read | 6/6 | 0.2731 | 0.07058 | 0.75207 | 0.17735 | 0.41562 (6/6) |
| factor | identity | 6/6 | 3.128 | 1.00000 | 0.00000 | 0.00000 | — (0/6) |
| factor | clause | 6/6 | 1.7392 | 0.44712 | 0.55003 | 0.00285 | 0.06404 (6/6) |
| factor | value | 6/6 | 1.102 | 0.00000 | 1.00000 | 0.00000 | — (0/6) |
| reversed | raw_prompt | 6/6 | 0.23751 | 0.98987 | 0.00329 | 0.00684 | 0.09880 (6/6) |
| reversed | prepared_query | 6/6 | 1.5435 | 0.00000 | 0.00000 | 1.00000 | — (0/6) |
| reversed | decoder_query | 6/6 | 0.35419 | 0.09739 | 0.27968 | 0.62293 | 0.02639 (6/6) |
| reversed | presented_mesh_input | 6/6 | 0.37738 | 0.03660 | 0.82726 | 0.13614 | 0.39686 (6/6) |
| reversed | l5 | 6/6 | 1.4289 | 0.20562 | 0.29480 | 0.49958 | 0.99973 (6/6) |
| reversed | decoder_read | 6/6 | 0.26234 | 0.04210 | 0.77468 | 0.18321 | 0.40141 (6/6) |

### Three-role diagnostic on the four original families

Each cell reports aligned / both flipped / wrong / ambiguous / weak / missing out of 96 correlated lookups. The first two bins together are the 03.3.1 definition of correct completion. Only aligned requires both known references to be correct. The floor is 0.50 and the required gap exceeds 0.05.

| Arm | Layer | Base | Order | Swap |
|---|---|---|---|---|
| stock | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| stock | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/16/80/0 |
| stock | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| query | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/16/80/0 |
| query | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| bound | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/16/80/0 |
| bound | decoder_query | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/0/0/96/0/0 |
| bound | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/8/0/88/0/0 |
| bound | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | decoder_read | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/0/0/96/0/0 |
| factor | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| factor | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/16/80/0 |
| factor | decoder_query | 16/0/0/80/0/0 | 16/0/0/80/0/0 | 0/0/0/96/0/0 |
| factor | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/60/0/36/0/0 |
| factor | l5 | 16/0/0/80/0/0 | 4/0/0/92/0/0 | 0/0/0/72/24/0 |
| factor | decoder_read | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/32/0/64/0/0 |
| factor | identity | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 96/0/0/0/0/0 |
| factor | clause | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/28/0/68/0/0 |
| factor | value | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| reversed | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| reversed | prepared_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/16/80/0 |
| reversed | decoder_query | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | presented_mesh_input | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/60/0/36/0/0 |
| reversed | l5 | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| reversed | decoder_read | 48/0/0/48/0/0 | 48/0/0/48/0/0 | 0/24/0/72/0/0 |

## Seed 1888

[All outputs and decision IDs](decisions-1888.csv)

Lexical controls out of eight. Fresh 0, post-training 6, factor inactive 6. A qualified = False. All checks passed = False.

| A wave | Examples | Ticks | Mesh updates | Dendritic updates |
|---|---|---|---|---|
| 1 | 12 | 120 | 24 | 24 |
| 2 | 12 | 120 | 24 | 24 |
| 3 | 12 | 120 | 21 | 24 |

### Free answers

Exact includes EOS. Events, absent decisions, correct key rows and ticks refer to the 36 primary prompts. Stock bypasses routing. Query logs addresses without using them. The two stress columns count familiar and red targets in the same 12 prompts.

| Arm | Original /24 | Transfer /12 | Primary /36 | Familiar /6 | Red /6 | First events /36 | Absent decisions | Correct key /36 | Ticks |
|---|---|---|---|---|---|---|---|---|---|
| stock | 11 | 8 | 19 | 6 | 0 | 36 | 0 | — | 470 |
| query | 11 | 8 | 19 | 4 | 0 | 36 | 0 | 36 | 478 |
| bound | 23 | 12 | 35 | 6 | 0 | 36 | 0 | 36 | 446 |
| factor | 23 | 12 | 35 | 6 | 0 | 36 | 0 | 36 | 454 |
| reversed | 1 | 2 | 3 | 2 | 0 | 36 | 0 | 36 | 448 |

All family counts below are exact out of six.

| Family | stock | query | bound | factor | reversed |
|---|---|---|---|---|---|
| objects | 2 | 2 | 6 | 6 | 0 |
| names | 3 | 3 | 6 | 6 | 0 |
| new_objects | 3 | 3 | 6 | 6 | 0 |
| new_names | 3 | 3 | 5 | 5 | 1 |
| transfer_objects | 3 | 4 | 6 | 6 | 0 |
| transfer_names | 5 | 4 | 6 | 6 | 2 |
| red_objects | 3 | 2 | 3 | 3 | 1 |
| red_names | 3 | 2 | 3 | 3 | 1 |

### Paired primary differences

Factor compared to each control. Margin changes use only prompts where both first decisions had a physical event. Decisions with missing events remain in the exact totals.

| Control | Gains | Losses | Joint events /36 | Margin up | Margin down | Median change |
|---|---|---|---|---|---|---|
| stock | 16 | 0 | 36 | 33 | 3 | 0.71797 |
| query | 16 | 0 | 36 | 36 | 0 | 0.52896 |
| bound | 0 | 0 | 36 | 26 | 10 | 0.08496 |
| reversed | 32 | 0 | 36 | 36 | 0 | 1.39836 |

- Versus stock. Gained objects.base.0, objects.base.1, objects.swap.1, objects.para.1, names.base.0, names.swap.0, names.para.1, new_objects.base.0, new_objects.swap.0, new_objects.para.0, new_names.swap.1, new_names.para.1, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.para.1, transfer_names.swap.1. Lost none.
- Versus query. Gained objects.base.1, objects.swap.0, objects.swap.1, objects.para.1, names.base.0, names.swap.1, names.para.0, new_objects.base.0, new_objects.swap.0, new_objects.para.0, new_names.swap.1, new_names.para.0, transfer_objects.swap.0, transfer_objects.swap.1, transfer_names.swap.0, transfer_names.swap.1. Lost none.
- Versus bound. Gained none. Lost none.
- Versus reversed. Gained objects.base.0, objects.base.1, objects.swap.0, objects.swap.1, objects.para.0, objects.para.1, names.base.0, names.base.1, names.swap.0, names.swap.1, names.para.0, names.para.1, new_objects.base.0, new_objects.base.1, new_objects.swap.0, new_objects.swap.1, new_objects.para.0, new_objects.para.1, new_names.swap.0, new_names.swap.1, new_names.para.0, new_names.para.1, transfer_objects.base.0, transfer_objects.base.1, transfer_objects.swap.0, transfer_objects.swap.1, transfer_objects.para.0, transfer_objects.para.1, transfer_names.swap.0, transfer_names.swap.1, transfer_names.para.0, transfer_names.para.1. Lost none.

### Geometry on six primary families

Nearest base neighbor after exchange, counted as identity / attribute / tie / unavailable out of 12. Directional cosines show the median and available families out of six. Final columns are median cosine distances over observed pairs with support. Explicit slots are input controls. None of their lookups enter generation.

| Arm | Layer | Nearest | Identity axis | Property axis | Change entity | Change property | Reorder |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 12/0/0/0 | 0.98686 (6/6) | -0.26464 (6/6) | 0.05743 (12/12) | 0.00070 (12/12) | 0.00092 (12/12) |
| stock | prepared_query | 2/2/8/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.43722 (12/12) | 0.43722 (12/12) | 0.43722 (12/12) |
| stock | decoder_query | 3/3/6/0 | -0.83525 (4/6) | -0.83525 (4/6) | 0.11383 (12/12) | 0.11383 (12/12) | 0.11383 (12/12) |
| stock | presented_mesh_input | 3/3/6/0 | -0.77972 (4/6) | -0.77972 (4/6) | 0.01884 (12/12) | 0.01884 (12/12) | 0.01884 (12/12) |
| stock | l5 | 3/3/6/0 | -0.85345 (6/6) | -0.85345 (6/6) | 0.25220 (12/12) | 0.25220 (12/12) | 0.25220 (12/12) |
| stock | decoder_read | 3/3/6/0 | -0.72802 (6/6) | -0.72802 (6/6) | 0.01485 (12/12) | 0.01485 (12/12) | 0.01485 (12/12) |
| query | raw_prompt | 12/0/0/0 | 0.98686 (6/6) | -0.26464 (6/6) | 0.05743 (12/12) | 0.00070 (12/12) | 0.00092 (12/12) |
| query | prepared_query | 2/2/8/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.43722 (12/12) | 0.43722 (12/12) | 0.43722 (12/12) |
| query | decoder_query | 9/3/0/0 | -0.46279 (6/6) | -0.83542 (4/6) | 0.10506 (12/12) | 0.09097 (12/12) | 0.09051 (12/12) |
| query | presented_mesh_input | 9/3/0/0 | 0.02919 (6/6) | -0.73802 (4/6) | 0.02056 (12/12) | 0.01672 (12/12) | 0.01559 (12/12) |
| query | l5 | 7/5/0/0 | -0.39695 (6/6) | -0.72939 (6/6) | 0.25307 (12/12) | 0.25307 (12/12) | 0.13474 (12/12) |
| query | decoder_read | 8/4/0/0 | -0.17572 (6/6) | -0.74117 (6/6) | 0.01532 (12/12) | 0.01492 (12/12) | 0.01182 (12/12) |
| bound | raw_prompt | 12/0/0/0 | 0.98686 (6/6) | -0.26464 (6/6) | 0.05743 (12/12) | 0.00070 (12/12) | 0.00092 (12/12) |
| bound | prepared_query | 2/2/8/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.43722 (12/12) | 0.43722 (12/12) | 0.43722 (12/12) |
| bound | decoder_query | 9/3/0/0 | -0.12472 (6/6) | -0.40902 (6/6) | 0.14152 (12/12) | 0.10821 (12/12) | 0.08731 (12/12) |
| bound | presented_mesh_input | 2/10/0/0 | 0.42098 (6/6) | 0.59810 (6/6) | 0.03506 (12/12) | 0.05798 (12/12) | 0.01492 (12/12) |
| bound | l5 | 4/8/0/0 | 0.09800 (6/6) | 0.59459 (6/6) | 0.03042 (12/12) | 0.25367 (12/12) | 0.01026 (12/12) |
| bound | decoder_read | 3/9/0/0 | 0.17606 (6/6) | 0.47372 (6/6) | 0.01608 (12/12) | 0.03112 (12/12) | 0.00756 (12/12) |
| factor | raw_prompt | 12/0/0/0 | 0.98686 (6/6) | -0.26464 (6/6) | 0.05743 (12/12) | 0.00070 (12/12) | 0.00092 (12/12) |
| factor | prepared_query | 2/2/8/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.43722 (12/12) | 0.43722 (12/12) | 0.43722 (12/12) |
| factor | decoder_query | 3/9/0/0 | -0.42925 (6/6) | -0.23412 (6/6) | 0.10344 (12/12) | 0.12138 (12/12) | 0.08838 (12/12) |
| factor | presented_mesh_input | 2/10/0/0 | 0.00150 (6/6) | 0.73610 (6/6) | 0.02104 (12/12) | 0.09136 (12/12) | 0.01443 (12/12) |
| factor | l5 | 3/9/0/0 | -0.03715 (6/6) | 0.93809 (6/6) | 0.01171 (12/12) | 0.25415 (12/12) | 0.00585 (12/12) |
| factor | decoder_read | 2/10/0/0 | -0.13204 (6/6) | 0.70674 (6/6) | 0.01453 (12/12) | 0.04414 (12/12) | 0.00713 (12/12) |
| factor | identity | 12/0/0/0 | 1.00000 (6/6) | — (0/6) | 0.93401 (12/12) | 0.00000 (12/12) | 0.00000 (12/12) |
| factor | clause | 2/10/0/0 | 0.99786 (6/6) | 0.99714 (6/6) | 0.21920 (12/12) | 0.26552 (12/12) | 0.00000 (12/12) |
| factor | value | 0/12/0/0 | — (0/6) | 1.00000 (6/6) | 0.00000 (12/12) | 0.29171 (12/12) | 0.00000 (12/12) |
| reversed | raw_prompt | 12/0/0/0 | 0.98686 (6/6) | -0.26464 (6/6) | 0.05743 (12/12) | 0.00070 (12/12) | 0.00092 (12/12) |
| reversed | prepared_query | 2/2/8/0 | -1.00000 (5/6) | -1.00000 (5/6) | 0.43722 (12/12) | 0.43722 (12/12) | 0.43722 (12/12) |
| reversed | decoder_query | 5/7/0/0 | -0.48722 (6/6) | -0.34280 (6/6) | 0.10390 (12/12) | 0.11071 (12/12) | 0.08813 (12/12) |
| reversed | presented_mesh_input | 2/10/0/0 | -0.15272 (6/6) | 0.71091 (6/6) | 0.01485 (12/12) | 0.08521 (12/12) | 0.01663 (12/12) |
| reversed | l5 | 2/10/0/0 | -0.03896 (6/6) | 0.97674 (6/6) | 0.00584 (12/12) | 0.25404 (12/12) | 0.00583 (12/12) |
| reversed | decoder_read | 2/10/0/0 | -0.31011 (6/6) | 0.66839 (6/6) | 0.00992 (12/12) | 0.04288 (12/12) | 0.01088 (12/12) |

### Factorial decomposition on primary prompts

Sum of centered squared norms over complete families, then the fractions due to entity, property and interaction. Alignment is the median absolute cosine of the main effects over families with both axes defined. See methods for the scene-level confound in the interaction term.

| Arm | Layer | Families | Energy | Entity | Property | Interaction | Alignment |
|---|---|---|---|---|---|---|---|
| stock | raw_prompt | 6/6 | 0.17774 | 0.98790 | 0.00428 | 0.00781 | 0.08267 (6/6) |
| stock | prepared_query | 6/6 | 1.3698 | 0.04505 | 0.04505 | 0.90991 | 1.00000 (2/6) |
| stock | decoder_query | 6/6 | 0.44177 | 0.17188 | 0.17188 | 0.65624 | 1.00000 (3/6) |
| stock | presented_mesh_input | 6/6 | 0.2173 | 0.26353 | 0.26353 | 0.47294 | 1.00000 (3/6) |
| stock | l5 | 6/6 | 0.99395 | 0.12494 | 0.12494 | 0.75011 | 1.00000 (3/6) |
| stock | decoder_read | 6/6 | 0.15566 | 0.26564 | 0.26564 | 0.46872 | 1.00000 (3/6) |
| query | raw_prompt | 6/6 | 0.17774 | 0.98790 | 0.00428 | 0.00781 | 0.08267 (6/6) |
| query | prepared_query | 6/6 | 1.3698 | 0.04505 | 0.04505 | 0.90991 | 1.00000 (2/6) |
| query | decoder_query | 6/6 | 0.39671 | 0.24814 | 0.15461 | 0.59725 | 0.88765 (5/6) |
| query | presented_mesh_input | 6/6 | 0.10625 | 0.38713 | 0.22986 | 0.38302 | 0.66372 (5/6) |
| query | l5 | 6/6 | 0.84317 | 0.13480 | 0.15843 | 0.70677 | 0.99683 (6/6) |
| query | decoder_read | 6/6 | 0.077716 | 0.31701 | 0.20895 | 0.47404 | 0.72936 (6/6) |
| bound | raw_prompt | 6/6 | 0.17774 | 0.98790 | 0.00428 | 0.00781 | 0.08267 (6/6) |
| bound | prepared_query | 6/6 | 1.3698 | 0.04505 | 0.04505 | 0.90991 | 1.00000 (2/6) |
| bound | decoder_query | 6/6 | 0.56552 | 0.36837 | 0.23205 | 0.39958 | 0.35342 (6/6) |
| bound | presented_mesh_input | 6/6 | 0.31633 | 0.28899 | 0.53265 | 0.17836 | 0.71078 (6/6) |
| bound | l5 | 6/6 | 1.1999 | 0.11666 | 0.40292 | 0.48042 | 0.52356 (6/6) |
| bound | decoder_read | 6/6 | 0.18998 | 0.27211 | 0.49270 | 0.23519 | 0.66248 (6/6) |
| factor | raw_prompt | 6/6 | 0.17774 | 0.98790 | 0.00428 | 0.00781 | 0.08267 (6/6) |
| factor | prepared_query | 6/6 | 1.3698 | 0.04505 | 0.04505 | 0.90991 | 1.00000 (2/6) |
| factor | decoder_query | 6/6 | 0.50185 | 0.19226 | 0.35562 | 0.45212 | 0.44574 (6/6) |
| factor | presented_mesh_input | 6/6 | 0.36664 | 0.16742 | 0.67934 | 0.15324 | 0.72602 (6/6) |
| factor | l5 | 6/6 | 1.2315 | 0.08469 | 0.47175 | 0.44356 | 0.10653 (6/6) |
| factor | decoder_read | 6/6 | 0.21478 | 0.17953 | 0.61067 | 0.20981 | 0.57903 (6/6) |
| factor | identity | 6/6 | 2.7942 | 1.00000 | 0.00000 | 0.00000 | — (0/6) |
| factor | clause | 6/6 | 1.5258 | 0.44971 | 0.54874 | 0.00155 | 0.06199 (6/6) |
| factor | value | 6/6 | 0.9499 | 0.00000 | 1.00000 | 0.00000 | — (0/6) |
| reversed | raw_prompt | 6/6 | 0.17774 | 0.98790 | 0.00428 | 0.00781 | 0.08267 (6/6) |
| reversed | prepared_query | 6/6 | 1.3698 | 0.04505 | 0.04505 | 0.90991 | 1.00000 (2/6) |
| reversed | decoder_query | 6/6 | 0.45357 | 0.21846 | 0.25146 | 0.53008 | 0.04062 (6/6) |
| reversed | presented_mesh_input | 6/6 | 0.26964 | 0.12024 | 0.72697 | 0.15279 | 0.35265 (6/6) |
| reversed | l5 | 6/6 | 1.1067 | 0.05718 | 0.51176 | 0.43106 | 0.09569 (6/6) |
| reversed | decoder_read | 6/6 | 0.1542 | 0.11601 | 0.66868 | 0.21531 | 0.22492 (6/6) |

### Three-role diagnostic on the four original families

Each cell reports aligned / both flipped / wrong / ambiguous / weak / missing out of 96 correlated lookups. The first two bins together are the 03.3.1 definition of correct completion. Only aligned requires both known references to be correct. The floor is 0.50 and the required gap exceeds 0.05.

| Arm | Layer | Base | Order | Swap |
|---|---|---|---|---|
| stock | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| stock | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/16/80/0 |
| stock | decoder_query | 16/0/0/80/0/0 | 0/0/0/96/0/0 | 4/4/8/80/0/0 |
| stock | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| stock | l5 | 16/0/0/80/0/0 | 0/0/0/48/48/0 | 0/0/0/96/0/0 |
| stock | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| query | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/16/80/0 |
| query | decoder_query | 16/0/0/80/0/0 | 0/0/0/96/0/0 | 4/0/4/88/0/0 |
| query | presented_mesh_input | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| query | l5 | 0/0/0/96/0/0 | 0/0/0/48/48/0 | 0/0/0/96/0/0 |
| query | decoder_read | 0/0/0/96/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| bound | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| bound | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/16/80/0 |
| bound | decoder_query | 96/0/0/0/0/0 | 24/0/0/72/0/0 | 4/0/8/84/0/0 |
| bound | presented_mesh_input | 96/0/0/0/0/0 | 32/0/0/64/0/0 | 0/0/4/92/0/0 |
| bound | l5 | 48/0/0/48/0/0 | 48/0/0/0/48/0 | 0/32/16/24/24/0 |
| bound | decoder_read | 16/0/0/80/0/0 | 0/0/0/96/0/0 | 0/0/0/96/0/0 |
| factor | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| factor | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/16/80/0 |
| factor | decoder_query | 48/0/0/48/0/0 | 4/0/0/92/0/0 | 4/4/4/84/0/0 |
| factor | presented_mesh_input | 96/0/0/0/0/0 | 24/0/0/72/0/0 | 0/24/4/68/0/0 |
| factor | l5 | 48/0/0/48/0/0 | 48/0/0/24/24/0 | 0/48/0/24/24/0 |
| factor | decoder_read | 16/0/0/80/0/0 | 8/0/0/88/0/0 | 0/4/0/92/0/0 |
| factor | identity | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 96/0/0/0/0/0 |
| factor | clause | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/0/8/88/0/0 |
| factor | value | 96/0/0/0/0/0 | 96/0/0/0/0/0 | 0/96/0/0/0/0 |
| reversed | raw_prompt | 48/0/0/48/0/0 | 20/0/0/76/0/0 | 48/0/0/48/0/0 |
| reversed | prepared_query | 0/0/0/96/0/0 | 0/0/0/16/80/0 | 0/0/0/16/80/0 |
| reversed | decoder_query | 16/0/0/80/0/0 | 0/0/0/96/0/0 | 0/0/4/92/0/0 |
| reversed | presented_mesh_input | 96/0/0/0/0/0 | 28/0/0/68/0/0 | 0/40/0/56/0/0 |
| reversed | l5 | 48/0/0/48/0/0 | 32/0/16/24/24/0 | 0/48/0/24/24/0 |
| reversed | decoder_read | 16/0/0/80/0/0 | 0/0/0/96/0/0 | 0/4/0/92/0/0 |
