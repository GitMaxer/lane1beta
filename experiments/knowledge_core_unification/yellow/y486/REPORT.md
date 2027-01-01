# Y486 — Narrow recurrent population restore, trained owner 27561

**Status:** diagnostic only; default off; no autonomous adaptation, new learning or speech claim. Exact same independently learned Y459 B/D-rest and source chart. Preregistered 24-tick source-free stock and actual narrow counterfactuals on two old and two new FIT wordings only. No held execution under unsuccessful gate.

## Design

Restore only native `moe_cortex.synaptic_mesh.population_state` (128 FP32 coordinates) from actual pre-carrier state into the post-carrier state. This is not a full native clock rewind. Explicit masked serialized owner complement checks every other byte, learned tensors, cached tokens, clocks/RNG, and actual value SHA. Second preregistered candidate additionally restores Y443 all instantaneous groups (separate complement check, exact transition chain). Identical current Mesh placebo writes same bytes. Ineligible diagnostic FULL rewind upper: all runtime state, clocks/RNG explicitly restored to pre-carrier pinned D/B owner. Actual 24 source-free physical ticks before rewind counted separately; not a matched native causal arm, not an implementable route policy. No weights or source field modified in any arm.

## Native FIT results

| Arm | Old | New | Eligible? |
|---|---:|---:|---|
| Original lexical | 2/2 | 2/2 | Baseline |
| 24 stock | 2/2 | 0/2 | Control |
| Mesh only | 2/2 | 0/2 | No |
| Mesh + instantaneous all | 2/2 | 0/2 | No |
| Current Mesh placebo | 2/2 | 0/2 | Control |
| Full rewind upper | 2/2 | 2/2 | **Ineligible** |

Both failed new margins remain negative. Stock −.0472703, −.0572482; Mesh −.0532846, −.0600119; Mesh+all −.0456545, −.0440057. Thus restoring prior recurrent population plus known instantaneous physical state is insufficient. Placebo reproduces exact raw score rows vs stock; full rewind upper reproduces exact score rows vs original lexical baseline, demonstrating retained learned projector/chart sufficiency, not viable carrier adaptation. No held lexical, event, neutral or sham runs under these failed candidates.

## Additional physically observed nonlearned state

All eight listed SLL temporal caches and current active IDs unchanged across carrier. Actual changed state: Mesh population all128 coords, L2 2.1079473; `_last_col_spikes` 10 and 41 coords per zone, L2 3.16228 and 6.40312; `_last_gate_weights` both coordinates, L2 .00492829; ALIF `theta` all128 both columns, L2 .794633 and .407335. These remain unchanged by the narrow Mesh + Y443 swaps; they identify additional distinct causal candidates, **not demonstrated causes**. Do not copy entire state or learned `theta_base` as an adaptation mechanism.

## Reproduction

`run.py --assets ... --native-dir ... --math-dir ... --out fit.json` actual exact state reload; `audit.py` independent raw scores/receipts and pre/post state/checkpoint SHA; `test_scope.py` focused test 1/1. Prepared `held.py` was not executed, not a validated artifact.

Independent audit PASS: 704 actual physical ticks including 96 explicitly rewound upper-control ticks (608 generation-probe net clock ticks); 44 exact full-vocabulary reconstruction rows, 24/24 natural EOS (4 immediate). Audit independently reopens exact evaluation-scope pin (distinct from external D-rest due to transactional evaluation), validates raw full rewind and stock placebo score equality. Initial audit compared the evaluation pin to the external pin; corrected the audit scope and reran, no native results changed. `actual.json` and `fit.json.gz` retain compact audit and full raw receipts.
