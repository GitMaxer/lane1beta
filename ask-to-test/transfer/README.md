# Native BPE context discrimination and transferred readout (2026-12-27)

Source: exact `main` `1a055539cb67f38c68f983d349c4dc9464847e33`; only ledger files changed. Fresh real `Flat.__init__` / Coincidence SLL, public GPT-2 BPE/VSA assets with hashes in receipt, stock stochastic physiology, native auto routing, no production checkpoint. No external classifier: `LocalProjector` receives the actual event feature after each native teacher-forced prediction and fits only the original W, ridge=.1, frozen all other learning. Three actual active BPE IDs (red, blue, EOS); this is explicitly a minimal context/termination gate, not unrestricted 50,257-token generation or G3. Public `pure_neural_generate_response` runs independent greedy free rollouts without receiving targets, records literal output, committed selected IDs and actual finish reason. Teacher capture shares native fast prefill, role binding, query selection, initial SON reset and distribution; teacher-prefix EOS does not replay the free search SON update, so free evaluation is separately measured. Each prompt starts from restored state (`evaluation_context`, single-owner backup cache); initial/trained state SHA checked at stage boundaries, no mutation other than W fit. No tuning on evaluation prompts.

## Fixed paired panel

Original English scenes contain both colors, both assignments, both queries. Same scene but alternate question must change answer. Same two objects and same question but assignment swap must also change answer. Balanced labels; no lexical object/color shortcut; unique prompt token sequences, train vs wrapper vs entirely new object pairs. Pilot: 8 train/4 new wrapper/4 novel objects (16 prompts, 8 opposite-label scene pairs). Full panel option: 16 train, 8 wrapper, 8 novel. Fit only train; unseen prompts never enter `LocalProjector` statistics. No prior checkpoint, no vocabulary augmentation based on holdout. A 50% single-color result is chance in this deliberately balanced binary content task, even if exact response+EOS succeeds for half.

## 4×256 native mode pilot, seed 71

16/16 content and 16/16 teacher-EOS positions have real native final Mesh support; train support `[4 red, 4 blue, 8 EOS]`. Actual native fast query allocated two prefill ticks and one physical tick per content/EOS in this fixture (cfg=4 maximum, not four actual ticks per decoder step). Frozen W only fit 13/16 on observed train events. First native features identical before/after W update for all 16 prompts; initial and trained runtime digests restored exactly; teacher/free first-token agreement 16/16 in each arm. The complete raw records (vectors, physical tick frames, actual logits, raw free responses) are `cpu-4x256-native-pilot.jsonl.gz`. 

| Free-generation group | n | Before: first correct | After: first correct | After: exact content + EOS | After both questions correct / pairs |
|---|---:|---:|---:|---:|---:|
| Train | 8 | 4 | 5 | 5 | 2/4 |
| New wrapper | 4 | 2 | 2 | 2 | 0/2 |
| New objects | 4 | 2 | 2 | 2 | 0/2 |

Before fit **0/16 exact+EOS**. After fit **16/16 stop via learned EOS**, yet heldout always emits literal `red` then EOS (8/8), yielding 4/8 correct by balanced chance; neither heldout scene pair discriminated. This is native acquired termination, **not learned contextual relation**. Train 5/8 exact+EOS is in-sample, not generalization. Every row's emitted response and decision trace is retained.

### Why the failure is worth investigating

Same objects / same question, opposite assignment of red↔blue: native query cosine mean 0.999825 train, 0.999618 wrapper, 0.999153 novel. First actual event feature cosine ≈0.999872, 0.991006, 0.998836. After fitting W, predicted first token flips correctly for only 1/4 train assignment pairs; 0/2 wrapper and 0/2 novel. This is descriptive evidence of near-aliasing upstream of the readout, not proof of mathematical infeasibility or a causal exclusive explanation. Re-test on full geometry, then compare the existing default-off ordered preparation `consistent` at matched budget; no activation in main.

## Reproduction

Run from the exact source checkout; install project dependencies. Use same public asset pair from [baseline](../baseline/README.md). Linux guard at `../baseline/linux_guard.py`, Windows official `tools/limited_run.py`. Set `PYTHONPATH` to pinned source; `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Script `native_bpe_context_transfer.py --assets <disposable-root> --zones 4 --width 256 --seed 71 --panel pilot --query-mode native`. `analyze_receipts.py <receipt.jsonl.gz>` computes paired contrast metrics without fitting/tuning.
