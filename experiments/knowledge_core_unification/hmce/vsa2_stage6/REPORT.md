# Stage 6 — Context-Conditioned Polysemy & Adaptive Semantic Microzones

31 December 2026. CPU seeds 8311/8317, common Wave16 commit
`635879821aae99caf09a74582ff2cbde66fcccaf`. Stage5 remains intact.
The working research branch is `multidemensionalHMCE2`.
The shared runtime's source identity is identical on both seeds:
`87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.

## Architecture / safety contract

One predicate BPE identity can name several source-supported semantic regions.
An input is a receipt of actual text, BPE IDs, exact predicate span, stock 64D
stimulus, predicate-excluded token geometry and a lexical control. One does
not supply a sense label at query time. Fit labels and sparse typed fields
are independent fixture annotations. Known semantic space always has 64
separately addressable categories; local simplex weights and level do not
create more category axes. This research does **not** make actual independently
observed native category fields for all 64 axes.

For each predicate, fit the region centers from independent fit groups.
Use one half of calibration to choose one versus two centers for each
supported sense and another to set local margin/radius; give priority to
simpler topology on ties. The contrast classifier is regularized ridge, not
native neuroplasticity. It is a read-only candidate layer, never a new
production fact owner. Unknown, unsupported, contradictory, stale or
source-mismatched input cannot silently become an authorized fact.
Externally declared alternatives keep exact masses and refuse all-or-none;
they are not model probabilities. Θ stays fixed as M changes; unaffected
predicate objects are reused. Journals reopen by trusted generation pin.

## 64 axes, adaptive microzone metric (synthetic controlled panel)

Each category independently has an ordinal level and 3-vertex simplex;
adaptive metric learns covariance shrinkage in the 3D local numerical
coordinates (two independent simplex tangent coordinates and scaled level).
The same category topology and number of vertices are preserved. Each axis
is fitted and calibrated separately on synthetic anisotropic samples.

| Metric | Seed 8311 | Seed 8317 |
|---|---:|---:|
| Held category cells | 16384 | 16384 |
| Isotropic correct | 11998 | 12023 |
| Adaptive correct | 15527 | 15511 |
| Adaptive axes | 64 | 64 |
| Masked observed correct / observed | 11566/12225 | 11666/12312 |
| Absent cells refused | 4159 | 4072 |

Combined accuracy 73.31% -> 94.72% (+21.41 percentage points).
The matched-information direct metric gives exactly the same predictions.
Parameters in this fixture: 7680 vs 3072 bytes. This is neither a compression
nor a universal VSA advantage. The synthetic anisotropy is favorable to the
adaptive metric; actual end-to-end typed native acquisition is separate.

## Exploratory and confirmation design

Exploratory: authored independent text groups over 6 identical-token
predicates (charge, draw, draft, file, strike, run), 18 senses, 21 distinct
annotated category axes. Initial hybrid adaptive global gate recovered only
62/108 known correct, with 4 wrong known and 2/36 unspecified-context false
admissions. A source split extension and local contrast gate were then
introduced. Fresh confirmation includes additional calibration and fresh
held groups; some original held groups reappear. This is not a double-blind
unseen corpus. Authored English panel only; narrow lexical cue dependence is
a real limitation. Results are repeated on two actual Wave16 initializations,
not two independent lexical datasets. Exact BPE equality is checked within
each predicate. Native input calls execute the actual common tokenizer and
64D encoding, but no cortical ticks are claimed for that panel.

## Confirmatory source / physical / owner results

Actual native observations per seed: 309, 309; BPE tokens 2716, 2716; codec events 19776, 19776. Runtime clocks were unchanged for these input-only tests.

### Context-conditioned sense qualification

Each row aggregates both CPU seeds (180 known and 60 unspecified held items). Accepted errors include known wrong senses and unknown false admissions. Admission calibrated without final held rows. Raw classifier correct is measured before admission.

| Representation and policy | Known correct | Known wrong | Unknown admitted | Known refused | Raw correct |
|---|---:|---:|---:|---:|---:|
| stock-single | 61 | 8 | 6 | 111 | 130 |
| stock-adaptive | 66 | 8 | 4 | 106 | 129 |
| stock-local-contrast-single | 63 | 7 | 8 | 110 | 134 |
| stock-local-contrast | 61 | 6 | 7 | 113 | 134 |
| native-single | 62 | 12 | 7 | 106 | 131 |
| native-adaptive | 57 | 13 | 7 | 110 | 132 |
| native-local-contrast-single | 53 | 9 | 3 | 118 | 133 |
| native-local-contrast | 56 | 10 | 3 | 114 | 133 |
| lexical-single | 118 | 6 | 2 | 56 | 148 |
| lexical-adaptive | 118 | 6 | 2 | 56 | 148 |
| lexical-local-contrast-single | 102 | 0 | 0 | 78 | 160 |
| lexical-local-contrast | 102 | 0 | 0 | 78 | 160 |
| hybrid-single | 116 | 7 | 2 | 57 | 148 |
| hybrid-adaptive | 117 | 8 | 4 | 55 | 148 |
| hybrid-local-contrast-single | 99 | 0 | 0 | 81 | 159 |
| hybrid-local-contrast | 98 | 0 | 0 | 82 | 159 |

The lexical-only gate is a strong baseline. The hybrid result is not proof of superior native semantics. Compare local single vs adaptive directly: additional centers are deliberately optional. The local gate uses only calibration, but only two newly authored held expressions per sense were added in the confirmation. Source-qualified here means declared independent groups and pins, not authenticated real-world identities.

### Acquisition, alternatives and actual owner

- Seed 8311: new-sense acquisition 0/10 -> 8/10, wrong 0 -> 0; 80 unaffected held outputs exact, unchanged Θ, exact conflict, revoke, reopen and stale guard. Full journal 1429912 bytes (not a compact memory claim). Qualified axes 21; adaptive lexemes 2.
  - Actual ExperienceCore acquisition: fact_only, 168 external fixture writes. Actual public observed-cue search: {'unknown': 90}, correct 0. Inferred query to lower-level HKB diagnostic only: 49/49 recovered, 49 correct, 0 wrong, both widths parity 49, flat parity 49. Owner digest unchanged while reading. 8 independent external revisions, frozen old view and rejection of obsolete cue.
  - Scoped default-policy charge-only owner: stock64: fact_only, held 0/15, {'unknown': 15}; context64: fact_only, held 0/15, {'unknown': 15}. No lowered threshold; external reference cue, not inferred sense.
  - Alternatives: charge alternative_refused ['electric', None], mass=[0.35, 0.65], executable=False; draw alternative_refused [None, 'pull'], mass=[0.35, 0.65], executable=False; file alternative_refused ['archive', None], mass=[0.35, 0.65], executable=False. Tampering with one source pin refuses the complete set.

- Seed 8317: new-sense acquisition 0/10 -> 5/10, wrong 0 -> 0; 80 unaffected held outputs exact, unchanged Θ, exact conflict, revoke, reopen and stale guard. Full journal 1430877 bytes (not a compact memory claim). Qualified axes 21; adaptive lexemes 0.
  - Actual ExperienceCore acquisition: fact_only, 168 external fixture writes. Actual public observed-cue search: {'unknown': 90}, correct 0. Inferred query to lower-level HKB diagnostic only: 49/49 recovered, 49 correct, 0 wrong, both widths parity 49, flat parity 49. Owner digest unchanged while reading. 8 independent external revisions, frozen old view and rejection of obsolete cue.
  - Scoped default-policy charge-only owner: stock64: fact_only, held 0/15, {'unknown': 15}; context64: fact_only, held 0/15, {'unknown': 15}. No lowered threshold; external reference cue, not inferred sense.
  - Alternatives: charge candidate_alternatives ['electric', 'legal'], mass=[0.35, 0.65], executable=False; draw candidate_alternatives ['art', 'pull'], mass=[0.35, 0.65], executable=False; file alternative_refused ['archive', None], mass=[0.35, 0.65], executable=False. Tampering with one source pin refuses the complete set.

Only 2/6 held alternative sets fully qualified; 4/6 refused without renormalization. Even if an alternative has correctly recovered candidates, there is no grounding of execution. A successful diagnostic HKB retrieval is not evidence that the shared observed-only route can consume inferred fields. The lower-level test and public route are deliberately kept separate.

### Real cortical CPU ticks and causal controls

456 physical ticks, 114 four-tick trials. Two 128-neuron columns, full original GPT2 vocabulary. Exact same cue across three independent source revisions. Two fit cue families and two held cue families per seed; fixed gain 0.65. Diagnostic readout trained on fit physical signals; native weights held fixed. This is a separate reference memory intervention, **not** a successful autonomous native route.

| Signal | 8311 bound | 8311 sham | 8317 bound | 8317 sham |
|---|---:|---:|---:|---:|
| D1 | 2/6 | 4/6 | 4/6 | 4/6 |
| D2 | 6/6 | 4/6 | 3/6 | 5/6 |
| D3 | 2/6 | 2/6 | 2/6 | 4/6 |
| D4 | 3/6 | 4/6 | 3/6 | 2/6 |
| D5 | 2/6 | 3/6 | 4/6 | 5/6 |
| D6 | 4/6 | 4/6 | 3/6 | 5/6 |
| D7 | 2/6 | 4/6 | 2/6 | 3/6 |
| all7 | 6/6 | 4/6 | 6/6 | 6/6 |
| mesh | 3/6 | 3/6 | 4/6 | 3/6 |
| l5 | 2/6 | 2/6 | 3/6 | 2/6 |
| spikes | 2/6 | 4/6 | 2/6 | 0/6 |
| router | 4/6 | 6/6 | 6/6 | 5/6 |
| gate | 2/6 | 2/6 | 3/6 | 2/6 |

Stock identical ambiguous cue produces all 6 refusals per metric per seed. Sham is a matched orthogonal transformation fixing all four cue directions and preserving the full input ensemble Gram, not a random unrelated signal. Flat code is an equal-information reference, not a different representation advantage.
- Seed 8311: FP32 Gram max error 3.44e-08, identical flat FP32 input=True, exact flat physical=True, exact revoked-stock and rollback=True / True.
  - Alpha gains, fit-only, total per-neuron branch gain preserved: learned_alpha: all7 6/6, MESH 3/6, max MESH difference 0; permuted_alpha: all7 6/6, MESH 3/6, max MESH difference 0.
  - D1–D7 individually ablated on one held input: max spike delta 0.0, max L5 delta 0.0, max MESH delta 5.7980645351563e-07.
- Seed 8317: FP32 Gram max error 1.95e-08, identical flat FP32 input=True, exact flat physical=True, exact revoked-stock and rollback=True / True.
  - Alpha gains, fit-only, total per-neuron branch gain preserved: learned_alpha: all7 6/6, MESH 4/6, max MESH difference 6.13e-07; permuted_alpha: all7 6/6, MESH 4/6, max MESH difference 4.01e-07.
  - D1–D7 individually ablated on one held input: max spike delta 1.0, max L5 delta 0.0, max MESH delta 0.26435738801956177.

The largest seed 8317 individual effect came from D4 (MESH L2 0.264357, spike L2 1); neither effect appeared on seed 8311. No demonstrated stable causal semantic superiority of the learned D1–D7 alpha gate; the matched sham can itself carry separable information. Different branch response readouts do not imply improved native speech, MESH or physiological specialization. Actual spike, MESH and L5 readouts must be judged separately. Chemistry traces include four available scalar fields (ACh, NE, DA, Ado); no verified 5-HT or ATP mechanism or intervention in this panel. There is no independent generation, retention or long-run online learning measurement. The source-grounded reference cue, fixed 4 ticks, limited held families and external ridge are important limitations. No production enablement.

### Next falsifiable direction
Investigate the transfer from typed branch contrast to actual soma and MESH at fixed incoming information: measure g_tree, somatic integration and threshold saturation; compare the existing centered-basal-drive opt-in with matched sham, gain/energy controls, direct equal-information readout, and native spike/decoder outcomes. This is a hypothesis, not a Stage6 proof. Extend observation-backed microzone types to all 64 dimensions and collect independently authored lexical families before activation.

### Evidence
15/15 Stage5, Stage6 and shared regression tests passed. See results_native.json, results_physical.json, results_exploratory.json and tests.log. Full raw experiment receipts are retained separately in a private evidence archive; no raw physiological journal is published in the research branch.
- stage6-native-exploratory.jsonl: 1296 lines; SHA256 `85440c63f2ebcd24579ca52a74d8a783902923e82e4352db232459847919fbda`.
- stage6-native-confirmation.jsonl: 3218 lines; SHA256 `390dd199950b089ac44fa629e0a28b16d30c6fdb1947b6375ee2867e274e610e`.
- stage6-native-final.jsonl: 4856 lines; SHA256 `5ab8949879f80db36857795a3c7c0cd3c25133a85e6bfcb4bd23f47754352293`.
- stage6-physical.jsonl: 114 lines; SHA256 `97c4bd16cceda58eeaca0ab1a81bd6ece80b10414440da689dbb682731ffe984`.
