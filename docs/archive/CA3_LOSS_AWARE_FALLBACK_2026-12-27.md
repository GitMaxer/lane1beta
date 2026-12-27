# Loss-aware CA3 fallback: causal correction, activation veto

**Research-only.** Baseline `fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267`, candidate implementation `d01bb147111dd3b607105f488eb7edde5adff122`. Candidate runtime source SHA-256 `789aedb8643e9f0ae6be6ff77cb6a4bc73b7657d3843717dc7ecb894c273d3f8`. No production checkpoint, private corpus, GPU, full G3, native physiological training or release claim. Independent causal evidence follows [Ask-to-Test #22](https://github.com/GitMaxer/lane1beta/issues/22).

## Mechanism and compatibility boundaries

The existing clause CA3 imprint/retrieval convention filters BPE pieces at length ≥3; final fallback used ≥4, which discarded `red`, `cup`, two-character names, punctuation, and parts of multilingual words. `CONTENT_STOP` also contains `not`. A global length change or revised stop-list cannot restore intact BPE evidence and would alter historical SDR memory addresses.

The explicit `query_preparation_mode='loss_aware'` is accepted only inside the actual read-only `evaluation_context()`, not by live generation or training. It preserves canonical/cleaned utterance processing, the exact old clause and fallback SDR address, and every previously admitted CA3 pole. If no old fallback row is admitted and filtering dropped tokens, its raw native sensory query is instead built from the **complete ordered token-ID sequence** of that already canonicalized/cleaned utterance. This includes short lexical pieces, punctuation, negation, and split UTF-8 bytes; no semantic-role blacklist, target input or decode-time answer restoration. For an empty bank, the raw cue is calculated with the complete ID sequence in the original fallback transmission. For nonempty-bank rejection, no second CA3 lookup is performed. The new mode uses the same native query and motor preparation, not a new decoder. Unmatched raw cues cannot manufacture selected-pole telemetry. Native `compute_stimulus_vec64()` still performs its existing weighted aggregation and temporal transmission; preserving IDs **is not** proof of an injective sensory representation or general role discrimination.

The old CA3 bank and learned W are not changed or reindexed. Downstream native hippocampal dynamics may still respond differently to a changed raw cue; this is precisely why the mode remains eval-only. Canonicalization/discourse stripping preceding fallback is not part of this intervention. A future training admission requires a new bound cue convention, migration/retention evidence against actual old learned competence, not a silent reinterpretation of existing rows.

## Actual public BPE fixture (seed 71, CPU 4×256, one thread)

Fresh stock native Flat with real GPT-2 BPE/VSA, three actual candidate output IDs red/blue/EOS, no forced spikes, frozen physiology. Sixteen balanced original short English scene prompts (8 training, 4 wrapper shifts, 4 novel-object shifts). Teacher poses the same two choices under opposite assignment/order; every free answer is independently decoded from rollback. Ten additional original short-name/negation/punctuation/Japanese-byte/Russian-lexeme stress prompts are **feature diagnostics only**, never fitted or assigned semantic labels. Fit only train eventful native 516D features using the existing W-only LocalProjector, separate match-specific coefficients; no heldout selection. All three fitted arms used identical `[4 red, 4 blue, 8 EOS]` support. Each arm 94 physical teacher/stress ticks, total 282; each free evaluation 64 native physical ticks, total 256. Complete query/features/scores, event flags, literal free output/committed IDs/finish, per-pair contrasts and fit support are in the raw receipt. Exact state rollback before each fit and after all evaluations, original W restored.

| Paired causal geometry | Stock native | Loss-aware fallback | Existing consistent ordered control |
|---|---:|---:|---:|
| Role assignment pairs jointly eventful | 8/8 | 8/8 | 8/8 |
| Exact assignment query / actual feature collisions | 2/8 / 2/8 | 0/8 / 0/8 | 0/8 / 0/8 |
| Additional lexical stress pairs jointly eventful | 5/5 | 5/5 | 5/5 |
| Exact lexical stress query / actual feature collisions | 5/5 / 5/5 | 0/5 / 0/5 | 0/5 / 0/5 |

Corrected fallback removes all observed exact collisions without suppressing events. But resulting assignment feature distances are only about 0.006–0.100; existing ordered control 0.660–0.915. On the fixed old-W evaluation, neither cue similarity nor row identity alone guarantees preserved output.

| Fit / actual free inference | Train exact content + learned EOS /8 | Wrapper /4 | Novel objects /4 | Both questions exact (train /4; heldout /4) |
|---|---:|---:|---:|---:|
| Native / native | 5 | 2 | 2 | 2 / 0 |
| Native W frozen / loss-aware | 4 | 2 | 2 | 1 / 0 |
| Loss-aware separately fitted / loss-aware | 7 | 2 | 2 | 3 / 0 |
| Consistent separately fitted / consistent | 8 | 2 | 3 | 4 / 1 |

All 16/16 queries in each free arm ended by learned EOS, so termination opportunities did not confound this **small** controlled experiment. On same native-fitted W, loss-aware retained only **3/5 previously correct train cases**, lost `train-0-0-1` and `train-1-0-0`, and gained one previously incorrect case. Previously correct wrapper 2/2 and novel 2/2 retained, but baseline heldout 4/8 is chance in this balanced binary task and is not sufficient evidence of retention. Separate loss-aware refit improves train 5→7, but heldout remains 4/8, zero both-correct heldout scenes. Existing consistent refit 5/8 heldout remains weak. **Activation veto:** no default change, no trained-state migration, no claim of semantic transfer. Further testing should compare sign-consistency on independently seeded fresh role/lexical families, real old learned episodes, real G3 and full vocabulary after language competence is established.

## Engineering verification and reproduction

- 8 focused tests (real tiny native CA3 owner with explicit unit BPE fixture) cover the five lexical loss witnesses, old bank exact pole retention, rejected nonempty bank no changed-address retry and guard/rollback; existing query/CA3/generation-admission and rollback suite **59 passed, 3 skipped**.
- Separate base/candidate direct native default entrypoints 9/9 raw signatures exact (three seeds × empty, actually imprinted matched, actually imprinted rejected row). Full source state, query/pole, scores/features, spikes and final Mesh source, physical tick, literal free outputs/receipt; exact within-owner restore. Compare both receipt files byte-for-byte, not normalized values. Stored unified receipt SHA-256 `7765a36cc1b61351ee5030df4669c71cd417f38f365fca309c29dcba8165ecad`.
- Run public-BPE probe using separate assets directory with official GPT-2 `data/gpt2/vocab.json` SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` and `merges.txt` SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`. Do not reuse a trained organism or private corpus.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.ca3_loss_aware --assets /path/to/disposable-public-assets --zones 4 --width 256 --seed 71 > ca3_loss_aware.jsonl
PYTHONHASHSEED=0 PYTHONPATH=.:tests python tools/probes/ca3_loss_aware_default_parity.py > default.json
python -m pytest -q tests/test_ca3_loss_aware_fallback.py tests/test_v7_query_preparation.py tests/test_role_query_parity.py tests/test_ca3_batch.py tests/test_wave34_native_generation_rollback.py tests/test_nightlab_07_generation_receipts.py tests/test_nightlab_07_language_admission.py
```

Run the candidate parity script against both pinned base and candidate Python imports (`PYTHONPATH=<checkout>:<checkout>/tests`) to compare defaults. Raw public-BPE receipt `ca3_loss_aware_public_bpe.jsonl.gz` compressed SHA-256 `1b5c42ccee0bc8994bedada9f0efb1e10b8920b80dee016490fc5bba79f6058f`, decompressed SHA-256 `176da6ac892154759fc5bdfd75658662d452ac9d5aca10df71d27db9b4c21482`. Contains only the original synthetic prompts and results (no trained checkpoint or private data). The raw parity receipt is `ca3_loss_aware_default_parity.json`.
