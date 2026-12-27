# Native 50,257-token competition: acquisition, retention and source-sphere controls

Independent CPU experiment on exact runtime main **fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267**; public GPT-2 BPE/VSA, fresh stock Flat/Coincidence SLL 4×256, seed 71, one thread, no private G3 checkpoint, no GPU, no runtime owner modifications. Extends the narrower five-token 16×1024 [Ask-to-Test lexical retention result at 3b8810a](https://github.com/GitMaxer/lane1beta/commit/3b8810a1eb2a20eb20a47c079d51002cf7a83913). All **50,257** actual native BPE IDs are registered in source order before any observation. No output shortlist, answer insertion, external inference decoder, forced scoring or post-Mesh bias. W-only detached fit; no biological lifelong learning or general-language claim.

Pair-balanced green/yellow A, orange/purple B are original short lexical identification prompts with explicit colors. Train has two wrapper families × both colors (4), heldout one unseen wrapper × both colors (2) per A and B. R trains a role/assignment quadruple (same objects, same scene with opposite question, assignment swap with same query); heldout is a single entirely different object/wrapper quadruple. These are small, controlled diagnostic panels, not independent linguistic domains.

## Actual free response plus learned EOS (all 50,257 competitors)

| Fit | A train / heldout | B train / heldout | R train / heldout |
|---|---:|---:|---:|
| Untrained A | 0/4, 0/2 | — | — |
| A centered Ridge | 4/4, 2/2 | — | — |
| A frozen-competitor CE | 4/4, 2/2 | — | — |
| B-only, both methods | 0/4, 0/2 | 4/4, 2/2 | — |
| Cumulative A+B, both methods | 4/4, 1/2 | 4/4, 2/2 | — |
| A+B+R centered Ridge | 4/4, 1/2 | 4/4, 2/2 | 4/4, 2/4 |
| A+B+R frozen-competitor CE | 4/4, 2/2 | 4/4, 2/2 | 4/4, 0/4 |

All 24 actual teacher positions eventful, 8 per stage. 106 actual free rollouts, 212 eventful decoder calls, 508 total physical ticks including discarded target-free prefill scouts, 327.03 s, guarded peak RSS 1192.6 MiB. All stage source restores exact, non-W state unchanged, original runtime restored at terminal (SHA `5d98a7d6ab029ca9c7bd45354f8a26fac37b5e017af0530303fa40498c59fc32`). Every first decision was eventful; A before fit mean target rank approximately 32,078 among the 50,257 actual native scores, 0/6 correct. A acquired 6/6 in both arms. B-only A retained 0/6; A+B retains 5/6 (4/4 train,1/2 heldout), B acquired 6/6. A+B+R CE retains all 11 previously correct A+B cases and recovers the missed A item; 12/12 lexical exact at the final arm. This is measured W-only retention, not perfect cumulative retention, and does not establish a native live-learning or biological retention mechanism.

Centered full-vocabulary Ridge collapses all unsupported output columns to the same absent-token weight. It is an algebraic baseline, not the strongest competition witness. Frozen-competitor CE trains only supervised columns; the full log-sum-exp includes all fixed unobserved initialized competitors during fitting and every native column competes at inference. The candidate is a byte copy of the full source W with updates only to supported columns; the diagnostic checks equality for every unsupported column (signed-zero byte-negative controls also exercised in tests). A CE preserves 50,254 other columns, training objective 86.899→9.437, max supported norm 7.896 vs source1.0; A+B preserves 50,252, objective 173.726→16.996, max norm9.443. Report norms, not a unit-sphere claim for these unrestricted fits.

**Role gate fails:** both ABR fits solve all four in-sample role contrasts. On the new heldout objects, centered 2/4 exact but **0/2 same-scene opposing-query pairs** and **0/2 assignment-swap pairs** both exact. Frozen-competitor CE 0/4 heldout (all four stop immediately via learned EOS despite genuine physical events; desired first-token ranks 3,2,2,3). No role generalization. There is no separate role-before-training comparison, so the R endpoint measures acquisition/transfer at the endpoint, not a causal improvement over an independently evaluated R baseline.

## Norm-matched actual native A follow-up

Separate CPU execution, same 4×256 / seed71 / 50,257 full vocabulary. Independently reproduced identical initial full runtime, non-W and W hashes, runtime-source and tokenizer order, all four prefill hashes and all eight physical feature hashes and complete A capture receipts, and identical centered/unconstrained fitted W SHA. Thus this is same observed training evidence, not just same nominal seed.

| A fit | Train exact+EOS | Heldout exact+EOS | Heldout signed full-vocab margins | Max supported norm |
|---|---:|---:|---|---:|
| Unconstrained frozen CE | 4/4 | 2/2 | +1.8030, +1.0493 | 7.896 |
| Same fitted directions projected to source norms | 4/4 | 2/2 | +0.2715, +0.2661 | 1.0 |
| Explicit source-sphere projected-gradient full-vocab CE | 4/4 | 2/2 | +0.2190, +0.1779 | 1.0 |

Both unit-norm arms keep the other 50,254 initialized columns unchanged and actual raw native first-token rank1 on all six cases; both are actual physical free measurements, not scores obtained before normalizing W. Projection max source-norm error 2.29e-9; sphere fit max norm error 3.54e-9. Bounded sphere CE 28 accepted projected steps, objective 86.899→74.391; terminated on no decreasing step, not a claimed global optimum. Margin vs all competitors remains positive in these two heldout prompts despite high absolute full-vocabulary NLL. Norm inflation is not necessary for this specific lexical A skill. 30 genuine free rollouts, 66 eventful decoder calls, 154 physical ticks, 120.94 s, RSS1113.2 MiB; exact terminal source restored. A-only sphere controls **do not establish A+B retention under unit-sphere constraints**.

## Actual recovery-wire negative control: 2×128, five tokens

The first pilot exposed a real existing diagnostic limitation: canonical strict raw observer rejects stock recovery under `language_full_window=False` because `_present_language_window` returns the last window to the decoder while the chemistry clock includes earlier silent windows. Do not claim all physical frames from that suffix or force full-window mode. The offline observer independently reads each actual `Integrated.present` window, verifies contiguous physical ticks, verifies decoder-visible frames exactly match the last window (or the whole concatenated sequence where native full-window mode is already used), and matches real native ledger/commit/termination. No owner hook or runtime behavior is modified; wrappers are scoped and removed.

Actual negative pilot (earlier local observer implementation, before exposure-receipt validation and release-policy assertion refinements in the committed full-run entry point): 106 free decisions, 212 actual physical frames vs 106 decoder-visible frames, 106 extra recovery windows; all onsets eventless. 24 teacher positions, 36 actual frames vs 24 decoder-visible, 12 recovery windows, 12 genuine EOS events only; zero content support. All lexical/role acquisition and retention gates negative / no positive baseline. 532 physical ticks, 239.81 s, terminal exact rollback. The 4×256 full run had 212 free + 24 teacher actual frames and all were decoder-visible (no recovery required); same distinction verified, no fabricated frames.

## Reproduction / evidence integrity

Public assets `<assets>/data/gpt2/vocab.json` SHA256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` and `merges.txt` SHA256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`. Source fixes are only outside runtime. Script and tests under `tools/probes/native_full_vocab_retention.py` / `tests/test_native_full_vocab_retention_probe.py`.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/probes/native_full_vocab_retention.py --assets /path/to/disposable-assets --output /tmp/full.jsonl --zones 4 --width 256 --vocabulary full --panel tiny --through R --fit-steps 40 --max-seconds 600
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/probes/native_full_vocab_retention.py --assets /path/to/disposable-assets --output /tmp/sphere.jsonl --zones 4 --width 256 --vocabulary full --panel tiny --through A --sphere-controls --fit-steps 40 --max-seconds 180
python -m pytest -q tests/test_native_full_vocab_retention_probe.py
```

Actual run external CPU RSS guard 3 GiB; full wall cap 620s, no GPU. Nine focused tests pass: folded vs native full Ridge; direct full-logit CE objective; source-sphere/unsupported-column invariants including signed zeros; eventless and worst target rank; missing/duplicate/reordered actual and decoder-visible frames; scoped owner observer exception cleanup; training receipt leakage/tamper rejection; no target argument in actual generation call. Independent raw audit recomputed exact free/EOS metrics and frame totals, verified vocabulary-order SHA on every row, actual physical/decoder frame inventory, and terminal restore. [summary.json](summary.json) preserves aggregate raw-derived results and exact cross-process A evidence.

| Raw compressed ledger | Decompressed SHA256 | Compressed SHA256 |
|---|---|---|
| [full-vocab-4x256.jsonl.gz](full-vocab-4x256.jsonl.gz) | `968056e2a3c14eb8e1c3b27bb8ff0e051a4f56c987abb822e45a4d21babb055e` | `16c958d9851824ff1a1f3d05041da84d174cc3f2755ae137dab2fdc6b4a2b9bf` |
| [full-vocab-A-sphere.jsonl.gz](full-vocab-A-sphere.jsonl.gz) | `8253881ec0e2d84abdc09d5bbb77d678556237bfc598355476937db975088369` | `8deeac47764d3f473f0e5215c7bf4cb3907b6f1d53bb8d69f76d8cf15f7b135c` |
| [pilot-5-token-2x128-negative.jsonl.gz](pilot-5-token-2x128-negative.jsonl.gz) | `33ac8c7b705817d0a33e3f7590aff953949eff816d89f4fae0647502a2f65a48` | `3a7bd38b7ab03c07de07826a310326c3754844000bacac8a29f3cb5184bdeb6d` |

Exact full-run diagnostic source SHA256 `9b0f2459601e53bc68d90fba18cea373fe3ef87f7315b4b3a7e4413c8a960b67` (local diagnostic commit f477a5a); sphere-run source SHA256 `408b30f15ea5f9542cd98ce8e3b8d76d36dd4ae6d508b7cbf3b2053407310128` (local diagnostic commit ea823d8). Both native runtime source SHA256 `49095a219548737326a25e0dd19ed35fce7706ab711f457ec985edd3abbff1c1`. No checkpoints, private assets, weights, corpus or hidden teacher are in these artifacts. Keep explicit non-release status.

Next controlled experiments: multiple independent lexical/role families and seeds, matched AB sphere fitting with full-vocab retention, role direction and EOS opportunity across actual opposed prompts with question-only / same-scene swapped controls. Do not infer native semantic understanding, retention of unseen tasks, or permission to activate behavior from these narrow positive results.

### Subsequent source-identity reporting correction

The historical JSONL receipts above are unchanged and were generated on the pinned main runtime. Their legacy `source_main` field recorded that experiment's reference, not a dynamic Git checkout identity. New runs emit `source_schema: lane1.native_checkout_identity.v2`, `reference_main` (historical comparison only), actual `source_checkout_sha` (null when Git is unavailable, the source is an archive, or the Git root is unrelated), optional tracked-dirty flag, actual native `runtime_source_sha256` and the diagnostic file SHA256. A successful terminal summary requires these identities to match their observed start values. This reporting-only correction does not change fit, physical capture, inference or historical receipts.
