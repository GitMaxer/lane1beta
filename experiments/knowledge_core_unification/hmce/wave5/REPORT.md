# HMCE2 Wave 5 — Dendritic Contrast Restoration & Phase-Conditioned Sequence Attractors

**Experimental, opt-in. Research branch only.** Exact Wave 4 base
`3da0536aa341e2b015a4d590b4eca7d54cf813d5`; native Wave 5 implementation
`cfaa255c6c1ba6065bf3e35751385543808c8831`. No main/master, integration branch,
checkpoint or vocabulary modification. See [PROTOCOL.md](PROTOCOL.md).

## Implementation

1. Actual branch-local threshold and drive hooks in `DendriticTree.step`:
   balanced residual redistribution, a cap on per-neuron summed branch drive,
   and a causal threshold depending on real positive dendritic input and past
   plateau duty. Distinct from modifying target scores or injecting spikes.
2. Observed-position/signed-role phase frame in the native SLL projector
   input and adjoint, using an orthogonal diagonal Walsh operator. The native
   score receipt pins the frame as well as native physical history. The frame
   is fixed; the learned anchors and synapses are adaptive. It does not
   assert a learned phase code or an expected sequence length.
3. Native readout eligibility anchored by role/position/teaching phase;
   actual event-qualified Mesh, basal and apical receivers remain bounded by
   their native proposal norms. No contact sprouting or extra target lookup.
4. Bounded owner-native optional D7 state, with source/model/role-qualified
   retrieval of actual previously observed query-phase drive, checkpoint
   validation and exact snapshot restore. No target IDs or reference answers.
   This is SLL state, not new CA3 circuitry or a persistent hippocampal model.

## Native test and reproducibility

Native Flat / Coincidence SLL using entire 50,257-token BPE output inventory,
2 columns x 128 neurons, 4 ms dwell, CPU PyTorch 2.16.0+cpu, one thread,
independently initialized seeds 8311/8317. Three arms restored from exactly the
same initialized owner within each seed. `wave4` is Wave 4 causal policy
*on this identical revised panel*, `frame` is Wave 4 + phase coordinate only,
`full` includes all new mechanisms. Training is native A then B; open two-token
prefix and final native lesson. The old Wave 4 panel is not used as the
matched numerical comparator because it had a different lexical inventory.

All four response classes share real BPE ` is` (ID 318); three references have
3 BPE content tokens and the fourth has 4. Native EOS (50256) or content is
therefore required at the same observed position 3. No target length or
future prefix enters the inference frame. Six held contexts after B include
an extra unseen role-swapped scene. Native generation uses its actual full
score argmax, exact physical provenance and one native recovery window, ends
on native EOS or a fixed 5-token budget, with verified exact rollback.

Exact package SHA-256 `003a085b4991901acf1adcf17ad90efb8e6b8892c0844030ba277f76455ae033`
(236 Python files), runner SHA-256
`192d36fe6793b0511ab4ea962dd50a41c1f76fd6f0bc2e060f34c9f6cb504152`.
BPE `merges.txt` SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`,
`vocab.json` SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`.
Linux executor: one thread and bounded wall time, instead of the repo's
Windows-specific Job Object limiter. The heavy native and pytest suites
run sequentially, not concurrently.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/knowledge_core_unification/hmce/wave5/native_sequence.py \
    --out wave5_native.jsonl --seeds 8311 8317 --modes full frame wave4
python experiments/knowledge_core_unification/hmce/wave5/pack_results.py wave5_native.jsonl
```

## Native acquisition results
Primary metric: exact independently generated reference content **and native learned EOS**. First/two-token prefix scores are secondary. `Held` is six after-B cases per seed (two A, four B).

| Seed | Arm | Complete after A /4 | First after B /10 | Two after B /10 | Complete after B /10 | Train /4 | Held /6 | Budget stops /10 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8311 | full | 3 | 8 | 8 | 2 | 2 | 0 | 5 |
| 8311 | frame | 3 | 8 | 8 | 2 | 2 | 0 | 6 |
| 8311 | wave4 | 0 | 1 | 1 | 0 | 0 | 0 | 10 |
| 8317 | full | 2 | 8 | 8 | 5 | 3 | 2 | 0 |
| 8317 | frame | 2 | 8 | 8 | 5 | 3 | 2 | 0 |
| 8317 | wave4 | 0 | 4 | 3 | 0 | 0 | 0 | 5 |

### Combined two-seed results, matched panel

| Arm | Complete after A /8 | First after B /20 | Two after B /20 | Exact completion /20 | Held complete /12 | Train complete /8 | New scene complete /4 | Early EOS /20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wave4 | 0 | 5 | 4 | 0 | 0 | 0 | 0 | 4 |
| frame | 5 | 16 | 16 | 7 | 2 | 5 | 1 | 2 |
| full | 5 | 16 | 16 | 7 | 2 | 5 | 1 | 2 |

| Arm | A complete after A /8 | A complete after B /8 | Same successes retained | A two-token successes retained | 3-token complete /14 | 4-token complete /6 | Position 3 correct given correct prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| wave4 | 0 | 0 | 0/0 | 3/4 | 0 | 0 | 0/0 |
| frame | 5 | 4 | 4/5 | 5/5 | 7 | 0 | 7/9 |
| full | 5 | 4 | 4/5 | 5/5 | 7 | 0 | 7/9 |

Position-3 conditional score is defined only for predictions having the correct three-token prefix and reaching decision 3. It tests EOS versus continuation without accepting a correct fourth prediction following an incorrect prefix. No case is scored with a reference-conditioned rollout. Zero-denominator conditional cells are undefined, not zero percent.

### Exact free-generation examples (after B, no reference conditioning)
The following examples are quoted from the authorized raw journals, including failures.

**Seed 8311, full:**
- A-train-1: `caution is needed` (learned_eos; exact=True).
- A-train--1: `routine is fine` (learned_eos; exact=True).
- B-train-1: `sender is first sender Phone` (token_budget; exact=False).
- B-train--1: `the receiver702 second weary` (token_budget; exact=False).
- B-held-1: `sender is first copies�` (token_budget; exact=False).
- B-held2-1: `sender isoutube cryptocurrencies outper` (token_budget; exact=False).
- B-held2--1: `prepares receiver Spice` (learned_eos; exact=False).

**Seed 8311, frame:**
- A-train-1: `caution is needed` (learned_eos; exact=True).
- A-train--1: `routine is fine` (learned_eos; exact=True).
- B-train-1: `sender is first sender Phone` (token_budget; exact=False).
- B-train--1: `the receiver702 second weary` (token_budget; exact=False).
- B-held-1: `sender is first copies�` (token_budget; exact=False).
- B-held2-1: `sender isoutube behaviourATION` (token_budget; exact=False).
- B-held2--1: `prepares receiver Spice` (learned_eos; exact=False).

**Seed 8311, wave4:**
- A-train-1: `caution is is is is` (token_budget; exact=False).
- A-train--1: `is is is is is` (token_budget; exact=False).
- B-train-1: `is is is is is` (token_budget; exact=False).
- B-train--1: `is is is is is` (token_budget; exact=False).
- B-held-1: `is is is is is` (token_budget; exact=False).
- B-held2-1: `is is is is is` (token_budget; exact=False).
- B-held2--1: `is is is is is` (token_budget; exact=False).

**Seed 8317, full:**
- A-train-1: `caution is needed` (learned_eos; exact=True).
- A-train--1: `routine is fine` (learned_eos; exact=True).
- B-train-1: `sender is first` (learned_eos; exact=True).
- B-train--1: `the receiver first` (learned_eos; exact=False).
- B-held-1: `sender is first` (learned_eos; exact=True).
- B-held2-1: `sender is first` (learned_eos; exact=True).
- B-held2--1: `the receiver Qt second` (learned_eos; exact=False).

**Seed 8317, frame:**
- A-train-1: `caution is needed` (learned_eos; exact=True).
- A-train--1: `routine is fine` (learned_eos; exact=True).
- B-train-1: `sender is first` (learned_eos; exact=True).
- B-train--1: `the receiver first` (learned_eos; exact=False).
- B-held-1: `sender is first` (learned_eos; exact=True).
- B-held2-1: `sender is first` (learned_eos; exact=True).
- B-held2--1: `the receiver Qt second` (learned_eos; exact=False).

**Seed 8317, wave4:**
- A-train-1: `caution is is is is` (token_budget; exact=False).
- A-train--1: `routine is is is is` (token_budget; exact=False).
- B-train-1: `sender` (learned_eos; exact=False).
- B-train--1: `the receiver the receiver receiver` (token_budget; exact=False).
- B-held-1: `is is` (learned_eos; exact=False).
- B-held2-1: `is is` (learned_eos; exact=False).
- B-held2--1: `is is` (learned_eos; exact=False).

## Native learning and physical constraints
| Arm | Teaching ticks | Native updates /50 | Eventless lessons | Sum applied projector delta L2 | Sum native Mesh update L2 | Contrast calls changed / calls | Branch budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| wave4 | 232 | 46 | 4 | 14.6799 | 0.001339 | 0/0 | 0 |
| frame | 232 | 43 | 7 | 15.2625 | 0.001246 | 0/0 | 0 |
| full | 232 | 43 | 7 | 15.2087 | 0.001245 | 464/464 | 0 |

Actual factor/receiver budgets: norm caps are upper bounds for the same native proposal; identical teaching ticks do not assert identical physical weight updates, spikes or metabolism.

| Full arm seed | Receiver | Changed proposal calls / admitted calls | Sum pre→post proposal norm | Violations |
|---:|---|---:|---:|---:|
| 8311 | mesh | 12/15 | 0.894422 → 0.36405 | 0 |
| 8311 | basal_contacts | 33/120 | 2.97658e-06 → 2.97658e-06 | 0 |
| 8311 | apical_contacts | 0/120 | 0 → 0 | 0 |
| 8311 | readout | 2/15 | 30.0251 → 29.8931 | 0 |
| 8317 | mesh | 15/16 | 0.743078 → 0.409306 | 0 |
| 8317 | basal_contacts | 44/128 | 3.15604e-06 → 3.15604e-06 | 0 |
| 8317 | apical_contacts | 0/128 | 0 → 0 | 0 |
| 8317 | readout | 3/16 | 32.0256 → 31.7355 | 0 |

Observed skipped full-arm lessons (native `no_mesh_winner_event`):
- Seed 8311: A {}; B {'closure': 2, 'content': 1, 'onset': 1}.
- Seed 8317: A {}; B {'content': 3}.

## Same-owner frozen physiology: role swap at actual onset
Each seed: two B role prompts, same trained full owner and initial chemistry, 9 matched conditions. Normalized L2 difference `||a-b||/(||a||+||b||)` is descriptive; zero/zero indicates absence, not knowledge equivalence. Contrast ratio across distinct layers is not information fidelity.

| Seed | Drive | Adaptive threshold | Fast ALIF release | Mesh winners (role +/−) | D raw | D drive | Formal L5 | Mesh | Framed features |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 8311 | balance | 0 | 0 | [4, 4] | 0.40211 | 0.01237 | 0.01282 | 0.01281 | 0.60878 |
| 8311 | balance | 0 | 1 | [41, 44] | 0.40575 | 0.01201 | 0.41983 | 0.03567 | 0.60034 |
| 8311 | balance | 1 | 0 | [8, 4] | 0.40211 | 0.01404 | 0.01282 | 0.40847 | 0.61702 |
| 8311 | balance | 1 | 1 | [38, 45] | 0.40554 | 0.01374 | 1.00000 | 0.03333 | 0.60042 |
| 8311 | center | 0 | 1 | [0, 0] | 0.39920 | 0.29002 | 0.00000 | 0.00000 | 0.00000 |
| 8311 | off | 0 | 0 | [4, 4] | 0.40211 | 0.00908 | 0.01282 | 0.01281 | 0.60878 |
| 8311 | off | 0 | 1 | [41, 44] | 0.40575 | 0.00890 | 0.41983 | 0.03567 | 0.60034 |
| 8311 | off | 1 | 0 | [8, 4] | 0.40211 | 0.01079 | 0.01282 | 0.40847 | 0.61702 |
| 8311 | off | 1 | 1 | [38, 45] | 0.40554 | 0.01067 | 1.00000 | 0.03333 | 0.60042 |
| 8317 | balance | 0 | 0 | [0, 0] | 0.26271 | 0.01050 | 0.00000 | 0.00000 | 0.00000 |
| 8317 | balance | 0 | 1 | [47, 49] | 0.24630 | 0.01007 | 0.26980 | 0.06261 | 0.51689 |
| 8317 | balance | 1 | 0 | [0, 0] | 0.26271 | 0.01117 | 0.00000 | 0.00000 | 0.00000 |
| 8317 | balance | 1 | 1 | [43, 47] | 0.24631 | 0.01059 | 0.00352 | 0.02846 | 0.51396 |
| 8317 | center | 0 | 1 | [0, 0] | 0.26271 | 0.18738 | 0.00000 | 0.00000 | 0.00000 |
| 8317 | off | 0 | 0 | [0, 0] | 0.26271 | 0.00881 | 0.00000 | 0.00000 | 0.00000 |
| 8317 | off | 0 | 1 | [47, 46] | 0.24630 | 0.00876 | 0.00353 | 0.02519 | 0.51546 |
| 8317 | off | 1 | 0 | [0, 0] | 0.26271 | 0.00917 | 0.00000 | 0.00000 | 0.00000 |
| 8317 | off | 1 | 1 | [43, 47] | 0.24631 | 0.00902 | 0.00352 | 0.02846 | 0.51396 |

The complete tonic-centered comparator increased raw-to-drive separation but silenced both role contexts on each seed. Balanced redistribution increased drive contrast over `off` in all matched same-owner combinations without that silence. Fast adaptation release was strongly causal for onset winner recovery; adaptive threshold lowering alone did not rescue seed 8317 without release. No observed plateau contrast emerged; do not infer apical learning or restoration of all D1–D7 semantics. ATP and physical receipts are in the raw ledger and derived diagnostics; no equivalent energy claim.

## Local teaching factor ablations
Each row: same trained full owner, same one native A+ final lesson (4 targets), 18 physical ticks. `*_off` selectively reverts the corresponding intervention to the native receiver, not disabling that module. These are local causal write measurements, not independently trained endpoint acquisition arms.

| Seed | Factor | Native updates /4 | Actual Mesh delta L2 | Actual basal delta L2 | Actual apical delta L2 | Actual readout delta L2 | D7 recall |
|---:|---|---:|---:|---:|---:|---:|---|
| 8311 | full | 3 | 0.000111613 | 1.03722e-06 | 0 | 1.23578 | exact |
| 8311 | mesh_off | 3 | 0.000229887 | 7.6195e-06 | 0 | 1.23572 | exact |
| 8311 | basal_off | 3 | 0.000111613 | 9.83932e-07 | 0 | 1.23578 | exact |
| 8311 | readout_off | 3 | 0.000111613 | 1.03722e-06 | 0 | 1.24774 | exact |
| 8311 | D7_off | 3 | 0.000111613 | 1.03722e-06 | 0 | 1.23578 | withheld |
| 8317 | full | 3 | 0.000117636 | 1.65816e-06 | 0 | 1.24869 | exact |
| 8317 | mesh_off | 3 | 0.000265553 | 8.90423e-06 | 0 | 1.24869 | exact |
| 8317 | basal_off | 3 | 0.000117636 | 1.61396e-06 | 0 | 1.24869 | exact |
| 8317 | readout_off | 3 | 0.000117636 | 1.65816e-06 | 0 | 1.24869 | exact |
| 8317 | D7_off | 3 | 0.000117636 | 1.65816e-06 | 0 | 1.24869 | withheld |

Removing D7 suppresses exact recall in both seeds without an observed local teaching-write advantage for full versus D7-off. Removing Mesh restriction changes native Mesh and basal writes; removing basal restriction changes the actual basal write; readout anchor removal has a numerical effect in seed 8311 but not seed 8317 in this frozen lesson. Individual full-arm acquisition benefits are not established by these local ablations.

### D7 retention and source boundary

- `wave4`, after B: {'held': {'withheld': 12}, 'train': {'exact': 6, 'withheld': 2}}.
- `frame`, after B: {'held': {'withheld': 12}, 'train': {'exact': 6, 'withheld': 2}}.
- `full`, after B: {'held': {'abstain': 10, 'withheld': 2}, 'train': {'exact': 6, 'withheld': 2}}.
In full, exact retrieval is confined to admitted trained sources; the novel same-role cosine/margin rule abstains in this tested held panel. No semantic retrieval or independent D7 recall gain is established. Learned anchor vectors are part of the actual optional SLL state, with exact rollback. A positive same-source memory state is not a CA3 or durable episodic claim.

## Reproducibility and preservation
- Independent seed and exact start/restore: 6/6 arms; stock vs no-grant identical native decision rows: 6/6. All admitted native rollouts verify physical receipts and the complete 50,257 candidate inventory.
- Seed 8311: 348 matched main training ticks; 438.8 s wall, peak RSS 837.8 MiB.
- Seed 8317: 348 matched main training ticks; 427.6 s wall, peak RSS 837.8 MiB.
- Raw native JSONL SHA-256 `ff19b95ce1a1fda0cc31beff34d82678233cb008a95d16a43f44bcd95bcc13a5` (3018665 bytes).
- Raw shards are complete and lossless; concatenate **decompressed** `native_cpu_seed*.jsonl.gz` files in lexicographic order (individual shards can end in the middle of a JSON record). `native_cpu_summary.json.gz`, `native_cpu_aggregate.json` and `native_cpu_diagnostics.json` are derived from those records. The packer explicitly rejects incomplete seeds, incorrect same-owner rollback, runtime pins, candidate vocabulary or teaching ticks.

```bash
zcat native_cpu_seed*.jsonl.gz > reconstructed_wave5.jsonl
sha256sum reconstructed_wave5.jsonl
python analyze.py native_cpu_seed*.jsonl.gz --out reanalysis.json
```

## Regression

The selected CPU suite (Wave 5 invariants including actual SLL checkpoint
round-trip and native wrong-frame prediction-ticket rejection, Wave 4 and
Wave 3 policies/evidence, historical dendritic and prediction provenance,
scalable projector/events, native generation seams/recovery) ran 143 tests:
**137 passed, six failed**, one dependency deprecation warning. The six
failed test identities exactly match Wave 4's existing scalable event
batch-vs-sequential equivalence parameterizations, independently reproduced
on the unchanged Wave 3 base in Wave 4. All eleven Wave 5 tests passed.
See [native_regression.log](native_regression.log) and the existing
[Wave 4 parent regression](../wave4/parent_scalable_events_regression.log).
The inherited failure is not hidden or fixed here. This is a selected native
regression suite, not a clean whole-repository test run.

## Decision and next research

**Native acquisition advances, experimental integration not qualified.** On
the actual matched shared-token/mixed-length panel Wave 4 completes 0/20 after
A→B and both `frame` and `full` complete 7/20 (35%). Both seeds reproduce
both previously taught A answers after B (4/4 trained A), but only 4/5 of all
previously complete A cases survive; after-A five included one held case which
was lost after B. Seed 8317 completes `sender is first` for the trained source
and both unseen positive-role B scenes. The negative-role, four-token
sequence remains unsolved (0/6). These constructed held scenarios do not
establish general language or memory competence.

The `frame`-only arm matches the full arm on all primary acquisition counts;
18/20 after-B native decision sequences are exactly identical (8/10 seed 8311,
10/10 seed 8317), including all seven complete successes.
therefore this experiment supports the role/observed-position coordinate
itself, not independent downstream benefit from contrast, threshold, local
anchor additions or D7 state. The latter mechanisms remain valuable as causal
probes of physical attenuation and eligibility, but are not qualified as
additional language capability. No new effective apical contact learning,
new structural contacts, stable perturbation-recovering sequence attractor
basin or generalized D7 retrieval is established. The fixed position frame is
a testable representation primitive, not a learned autonomous clock.

Recommended **Wave 6 — Event-Qualified Phase Recovery & Compositional Closure**:
(1) bounded same-position native recovery after measured no-winner teaching,
with an explicitly matched physical-tick/energy control and no synthetic
spikes; (2) learned content-transition/observed-prefix context as a complement
to the fixed position frame, to separate EOS from continuation when lengths
vary, including 3-, 4- and 5-BPE outcomes; (3) isolate plateau ignition versus
somatic saturation and selective apical contact qualification from ALIF
release; (4) validate exact old A retention, role-reversed held scenes and
perturbed prefixes with independent native rollouts, then test D7 removal and
retrieval in an independently trained matched arm. Do not merge to main or
multidimensional before complete held retention and mixed-length learning
improve consistently across larger independent panels and the inherited
scalable-event equivalence issue is resolved.
