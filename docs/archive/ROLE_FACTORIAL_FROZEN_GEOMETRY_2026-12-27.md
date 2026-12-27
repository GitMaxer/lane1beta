# Frozen, counterbalanced role geometry: wider separation is not transferable role direction

**Independent research only.** Exact main base `5abf6fb8920b6b1e00dad415f259095fef426ba6`, runtime source SHA-256 `595948f5deb8b19fd34a2e633140f9098ce5fcd4c66dc2eb6a48aac7d924cc89`. No changes to `ziwago/` or training, no fit, no external decoder, no native weight update, no production checkpoint/corpus, no GPU/full G3. This investigates the representational bottleneck independently of the earlier [Ask-to-Test lexical collision](https://github.com/GitMaxer/lane1beta/issues/22), CA3 loss-aware fit, CAM optimization and continual projector work.

## Counterbalanced panel and physical controls

Fresh native Flat, stock physiology, real GPT-2 BPE/VSA, three actual registered BPE labels `red`, `blue`, EOS; stock random W frozen. Seed 71, CPU, one thread. In each of six disjoint lexical families evaluate all four combinations of assignment (red/blue ↔ blue/red) and query (first/second noun). Same question with opposite assignment has **identical BPE token multiset** and different order; same scene with opposite question holds scene fixed. The first three families orient a diagnostic reference; three separate holdout families have new nouns, wrapper forms and one deliberately hybrid Cyrillic/English fragmented BPE family (not a translation task). Per family one semantically equivalent clause-reorder negative with same target, plus two identical question-only prompts deliberately assigned opposite diagnostic labels. No targets or answer labels enter a native sensory call. In total 32 prompts/mode, including 24 factorial rows, 6 reorder controls, 2 identical-question controls; 12 assignment and 12 question contrast pairs, 12 total heldout directions.

Compare `native`, `consistent`, `addressed`, existing `angle_control` (same ordered answer query, equal-angle rotated **physical prep**), and a temporary source-pinned fresh-bank-only `loss_aware` method matching the earlier causal lexical fix's empty-bank behavior. The latter is bound inside actual read-only evaluation only, with legacy SDR address untouched and no stored CA3 rows; never alters runtime files or installs a production hook. `addressed` has no stored episode address in this fresh owner and must remain unindexed, not be credited as a successful memory retrieval.

Capture raw sensory q, chosen query, actual prep-boundary input (instrumented argument to the existing native preparation path), actual Mesh-presented input and 516D decoder input, event flag and score vector from native SLL. Exact `decoder_input @ W == raw_score` for all observations. Eventless features never contribute a physical comparison. Per-prompt rollback verifies physical tick and W; full owner digest exact after each mode and at end. No fit or free behavior claim. Raw W target rank is only within its three registered columns, not full vocabulary.

## Diagnostic geometry (no decoder fitting)

For factorial cells x00, x01, x10, x11, orientations red,blue,blue,red, compute independent contrasts:

```
A = (x00+x01-x10-x11)/2      assignment main effect
Q = (x00+x10-x01-x11)/2      question main effect
I = (x00+x11-x01-x10)/2      assignment × query interaction
```

A large main-effect distance merely distinguishes scenes/questions. I measures the non-additive role contrast needed by this XOR-like family; its squared fraction is `||I||²/(||A||²+||Q||²+||I||²)`, undefined if all are zero. Within-family centered rank threshold `max(1e-12,1e-6*largest singular)`; interaction effective rank via squared singular-value entropy. Normalize nonzero I separately per family; average only available diagnostic train-family directions. Compare signed cosine of each red-minus-blue pair against this reference on heldout families; leave-one-family-out on train. No fitted decoder weights, target margin search or holdout-selected parameters. Compare all eight train-family sign flips as small descriptive negative controls, not a population statistical test. This is a fixed-direction diagnostic, not proof no nonlinear/generalizing readout exists.

Necessary interpretation gate, specified before 4×256 outcomes: all role pairs jointly eventful; no exact aliases; all 12 heldout oriented directions available and positive; every same-target clause-reorder distance no greater than the matched opposite assignment; identical input control exact and eventful. Even a pass is not deployment/semantic-learning evidence. This demanding gate intentionally rejects an incoherent role direction even when rank increases.

## Results

At **2×128, all five modes 0/160 actual first-decision events**. No feature rank/direction evidence manufactured from zeros. All 480 native ticks completed, exact restoration, peak RSS 414.64 MiB. Addressed genuinely unindexed and identical to consistent. Query-only comparisons do exist, but no claim about physical representation from them. Native assignment query aliases 4/12; loss-aware and ordered 0/12. On available heldout query-only directions native 6/8 positive (4 undefined), loss-aware 6/12, consistent 7/12; semantic reorder nuisance often larger than role distance.

At **4×256, all five modes 32/32 actual first-decision events** (160/160 total, same 96 physical ticks per mode, 480 total). Peak RSS 467.92 MiB, below 1.5 GiB guard. Exact source/W restored. Addressed was unindexed and 32/32 actual queries, features and raw scores identical to consistent. Angle-control answer queries were also exactly identical to consistent 32/32, physical prep differed 32/32; equal-angle cosine mismatch relative to native ≤7.99×10⁻⁸. This directly controls transport angle without deleting the actual ordered answer query.

| Physical decoder-input metric, 4×256 | Native | Loss-aware | Consistent | Addressed | Angle control |
|---|---:|---:|---:|---:|---:|
| Exact assignment aliases /12 | 4 | 0 | 0 | 0 | 0 |
| Exact opposite-query aliases /12 | 2 | 0 | 0 | 0 | 0 |
| Median assignment L2 | .02968 | .06389 | .72872 | .72872 | .70393 |
| Median opposite-query L2 | .73144 | .72123 | .91618 | .91618 | .92200 |
| Within-family feature rank (max18) | 13 | 18 | 18 | 18 | 18 |
| Interaction rank / effective rank (max6) | 4/1.558 | 6/5.470 | 6/4.300 | 6/4.300 | 6/4.773 |
| Median squared interaction share | .157% (5 defined) | .351% | 3.335% | 3.335% | 1.865% |
| Heldout oriented directions positive / available (12 total) | 7/8 | 7/12 | 7/12 | 7/12 | 5/12 |
| Heldout mean signed cosine | .03056 | .01180 | .06831 | .06831 | −.00047 |
| Heldout assignment positives / available | 4/4 | 4/6 | 4/6 | 4/6 | 3/6 |
| Heldout query positives / available | 3/4 | 3/6 | 3/6 | 3/6 | 2/6 |
| Same-target reorder farther than assignment / defined families | 4/4 | 5/6 | 6/6 | 6/6 | 5/6 |
| Raw frozen W target rank1 /24 (only 3 columns) | 12 | 12 | 9 | 9 | 10 |

Identical question-only control is exact and genuinely eventful for every 4×256 mode. Native hybrid UTF-8 family collapses all four cells, undefined interaction fraction, not a successful low-noise representation. The corrected fallback removes exact aliases in all families but directions remain scattered; high interaction rank actually reflects family-specific directions rather than a single transferable role axis. Consistent increases interaction energy ~21×, but the median interaction remains only 3.3%, the rest dominated by additive main effects. Sign-flip control positive heldout counts range [1,7] native, [5,7] loss-aware, [3,9] consistent/addressed, [5,7] angle; observed ordered positive count 7 is not above all null controls. The same-target clause reorders are often **farther** than the meaning-changing color assignment (ordered ratios 1.018–2.860). Angle control similarly expands distances and rank without preserving direction.

**All five arms vetoed by the stated gate at 4×256.** Loss-aware is a causal lexical information recovery, not coherent relational encoding. Ordered residual adds sensitivity but is not strictly superior in semantic invariance and heldout sign consistency. Do not activate either mode or spend GPU training time merely because features differ. No old W compatibility claim: W is untrained and frozen in this diagnostic. Previous actual learned W retention veto remains valid. Next research should isolate a target-blind role-relative representation that preserves clause-local argument order while treating independently equivalent fact order as nuisance; verify on new relation/grammar/tokenizer families, distinguishing temporal/causal order where reordering *changes* semantics. Do not hard-code answer-token selection or equate lexical matching with native language. This panel is small and deliberately constrained; no conclusion about full G3 or natural-language competence.

## Reproduction and evidence

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.role_factorial_geometry --assets /path/to/disposable-public-assets --shape 2x128 > role_factorial_2x128.jsonl
python -m tools.probes.role_factorial_geometry --assets /path/to/disposable-public-assets --shape 4x256 > role_factorial_4x256.jsonl
python -m tools.probes.role_factorial_summary role_factorial_4x256.jsonl
python -m pytest -q tests/test_role_factorial_geometry.py
```

The required public GPT-2 assets are `data/gpt2/vocab.json` SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`, `merges.txt` SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`. No private assets. Probe Linux resource gate checks peak RSS after each exact rollback and stops above 1536 MiB; 4×256 also run under 300s wall limit. Five deterministic tests passed (aligned versus reversed direction with same rank, additive-only distinct but zero interaction, eventless exclusions, temporary source-pin/scope, necessary gate veto). Raw data retain all actual public synthetic prompts, features, scores and physical observations; no learned weights/checkpoint or private corpus. Exact hashes:

| File | SHA-256 |
|---|---|
| `role_factorial_2x128.jsonl.gz` | `e66e88ff0d28e62fbe288bf5e70747d5e36b090e26e2482b2524c55fe562ccdb` |
| decompressed 2×128 JSONL | `8b64d866e1b4a9f9a9922d1ed075a511d3fb591fdede63bc9fd6f700d9ceeb77` |
| `role_factorial_2x128_summary.json` | `b57a151388d37f7f0842ffcdac055f86f671041d938c9eaccfffc97afcd8f000` |
| `role_factorial_4x256.jsonl.gz` | `f249e7f8c0da342322bebb762930bb3820c28d3aec449651af0d860338cfe588` |
| decompressed 4×256 JSONL | `810f04382555840a372bd9a4278deea1e193a4e73191817866f4025997c4b144` |
| `role_factorial_4x256_summary.json` | `e259a28d340b600814f5d856e9d97f4197f9d5fc77c965af8605479b614cd61b` |
