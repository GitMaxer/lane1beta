# Purple P76 — causal localization of P71 typed zoning within native dendritic component

**Detached native component and isolated one-equation source clones. No trained owner, native language efficacy, runtime/default change or biological fidelity claim. Release=false.** P71 matched typed topology produced stronger intended branch-local difference but weaker somatic role/reversal discriminability. P76 tests where this happens without fitting an answer map.

## Fixed design and exact reference

P71 source panel (32 actual V17f source-only base64 vectors plus supplied ordered references, role, attribute and wrapper BPE token, explicit reconstructed typed D64 lanes), code and results are individually SHA-pinned in localize.py. Same six native DendriticTree initializations, D64 K7 N64; stock typed-input random mask vs typed mask vs matched deranged mask, exact active branch weight multisets/fan-in, and same constructed input across layouts. First identity family R20/R22 development, second R24/R26 held; 8 source pairs per factor per family; not fitted on held or a distinct biological sample. Default gate primary gain1 neutral apical, stress gain4 source-context apical (synthetic high-gain, not actual x_ff amplitude). Fixed zero previous soma spike input, 32×1ms component calls and snapshots ticks4/32, no learning.

Exact native source [DendriticTree](https://github.com/GitMaxer/lane1beta/blob/f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8/ziwago/core/dendrite.py) SHA2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523. Stock calls actual method unchanged. Each source clone is compiled from exact native step, one explicit substring/expression changed, inverse splice reconstructs exact source, never installed in runtime. Vanilla clone controls six runs are byte identical to direct method. All 72 baseline snapshots match exact prior P71 prebranch, branch_v, plateau clock, activation and soma SHA. 294 scope checks prove unaffected stage hashes intact. Reconstructed alpha-weighted linear_sum and exact native soma formula reproduce actual output on every measured snapshot. 324 measured trajectories +6 vanilla parity trajectories =10,560 actual batched DendriticTree step calls; 337,920 component-source steps, not physical organism ticks.

One controlled change at a time:
- cascade_no_mix: retain tanh and omit only cross-branch lower-triangular mixing. Its effective operator norm differs; diagnostic ablation only.
- cascade_sign_sham: reverse off-diagonal signs (exact squared weight matrix / norm match), retaining native tanh.
- no_plateau_drive and no_Mg_drive: omit respective drive contribution only; leave voltage, local plateau state/clock and all durable weights intact.
- center_basal: existing opt-in removes instantaneous tonic nonlinearity.
- soma_linear_clamp: replace only soma saturating tanh output by existing nondeep linear clamp formula, preserve cascade and actual branch drive exactly. Not a proposed native optimization.
- alpha_roll: rotate existing positive alpha row weights across branches, exact per-neuron multiset/row norms, no training or per-source readout.
- Stress-only apical_disabled (dose ablation) and apical_common_sham (balanced equal-dose sham) maintain same source input, weights and branch_v. No manipulated teacher/target.

## Stage localization in the held identity family

Primary (gain1 neutral, tick32). Mean normalized relative pair distance (L2 gap / sqrt(sum squared norms)) across eight matched pairs, six seeds.

| Actual component stage or exact reconstruction | Role random→typed | Reversal random→typed | Wrapper context random→typed |
|---|---:|---:|---:|
| Raw branch projection | .267185→.287366 | .677425→.299704 | .277212→.404232 |
| Post-cascade | .271000→.305892 | .693780→.297051 | .261820→.388431 |
| Branch drive (native) | .023810→.027824 | .055795→.021634 | .021468→.041419 |
| Alpha linear sum (exact reconstruction) | .012482→.010220 | .014061→.010285 | .008182→.016241 |
| Somatic conductance (native) | .005867→.004950 | .006951→.004928 | .003929→.008172 |

**Role distinction is higher in typed raw/cascade/branch drive but first becomes lower than random at alpha population summation.** Existing saturating soma function compresses further in both. **Reversal already loses total distance at masked raw projection**, despite intended branch locality in P71; cascade not first cause. Wrapper nuisance becomes stronger at raw projection, survives and grows relative to desired structure at soma. This is a fixed component stage comparison with matched parameters/input; not proof of actual biological bottleneck.

## One-equation ablation results (held, primary gain1 tick32)

| Typed layout variant | Role | Reversal | Wrapper context | Mean soma |
|---|---:|---:|---:|---:|
| Stock native | .004950 | .004928 | .008172 | 7.019 |
| No cascade mixing | .004725 | .004201 | .008195 | 7.022 |
| Cascade sign-sham | .004519 | .004219 | .008272 | 7.028 |
| Alpha roll | .005023 | .004952 | .008039 | see full summary |
| No plateau drive | .004950 | .004928 | .008172 | 7.019 |
| No Mg drive | .003761 | .004031 | .004933 | see full summary |
| Center basal | .147306 | .124835 | .331643 | .149 |
| Soma-only linear clamp | .010220 | .010285 | .016241 | 4.704 |

Cascade removal does not recover reversal or role; equal-norm sign sham similar. No plateau contribution at primary norm1, so removal is exact identity there. Soma-only linear clamp increases semantic distances but also nuisance: upstream native state/drive/linear_sum all byte exact, so output compression is real, not a selective mechanism. Centered basal produces a big normalized-distance increase simply while collapsing mean output from7.019 to .149; raw held role L2 actually **decreases .39289→.24165**, and reversal raw .39312→.19674; wrapper context .33164 remains dominant normalized. No claim efficacy based on denominator inflation. Stress gain4 no-Mg and no-plateau changes affect saturation and role/reversal inconsistently; no default removal of native mechanisms. Full raw/normalized L2, saturation/plateau, both family/tick results in SUMMARY and complete compressed data.

Predeclared component-proxy gate (same for each proposed ablation, explicitly not a native efficacy gate): both role and reversal relative distances must improve vs typed baseline, wrapper must not increase, both role−wrapper and reversal−wrapper selective gaps must exceed stock random typed-input reference, no increased saturation; both tick4 and32, at least4/6 seeds in each development and held family. **Every ablation passes 0/6 seeds in development and 0/6 held** under that joint rule. No candidate promotion.

Next candidate should preserve source factor selectivity at alpha integration (not simply desaturate soma or disable biology) with structured initialized alpha arrangement under matched per-row weight multiset/norm, column dose, random/deranged controls and held source family. Reversal still requires a representation/fan-in solution at prebranch stage; do not treat alpha change as universal fix. Before actual whole-organism work, observe real zone_afferents/x_ff, current source eligibility, authentic branch-credit stamps, and independent acquired retention/new exact content+learned EOS, not reconstructed typed stimuli or raw somatic current alone.

## Reproduce

Use P71 delivery directory with exact SOURCE_PANEL.json, zoning.py and RESULTS.json.gz (SHA checked in script). CPU torch and pinned native repo on PYTHONPATH. Four unit tests, full result rerun byte-identical. Full compressed RESULTS contains all actual diagnostic runs, scope/state hashes, exact stage metrics, no donor archive duplication.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest -v test_localize
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B localize.py /path/to/P71 --out RESULTS.replay.json
    gzip -cd RESULTS.json.gz | cmp - RESULTS.replay.json
    python -B summarize.py RESULTS.replay.json --out SUMMARY.replay.json
    cmp SUMMARY.json SUMMARY.replay.json

An initial local script attempt failed before completing the first result due argument-count typo; corrected only snapshot call and unique clone splice check, no physical parameter or criterion changed. Subsequent actual runs and tests passed. No hidden threshold tuning.
