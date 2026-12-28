# Same-BPE-prefix semantic STOP / CONTINUE: negative native acquisition result

**Disposition: ABSTAIN — fresh acquisition gate failed.** Report/test-only; no runtime, model, scoring, activation, infrastructure or hardware changes. No fitted projector rescue, no length heuristic, no EOS offset, no heldout tuning. One bounded fresh CPU owner, not a language-capability or biological result.

## Predeclared experiment

Pinned main `4aa429014f4a06ddc96b5140081389e98d477b6b`, tracked clean; native runtime SHA256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`. Public GPT-2 assets verified by SHA256; actual BPE inventory and trained SLL vocabulary both 50,257. CPU one thread, seed 71, Flat 4×256 native Coincidence. Stock modules spiking/dendritic/hippocampus; three fixed balanced native waves, four train prompts, 30 target positions. Heldout prompts change both object nouns, retain familiar colors and query templates: lexical heldout only, no claim of broad independent generalization. Fixed teacher/native recovery 0 during training and read-only forcing; free 1 extra window max, release adaptation on, budget four positions, greedy(1,1) and beam(2,2). Fixed wall cap 325s plus external 355s timeout. Preregistration and actual BPE panel emitted before training.

Same scene per pair: first color only versus both colors in order. Response prefixes in pair A are identical GPT-2 token [4077] (green), CONTINUE second target 7872 (yellow); B prefix [10912] (orange), CONTINUE target 14032 (purple). STOP target 50256 (EOS). Identical ordinal 1, same prefix, opposite native teacher target; no hidden role input. Split A train lantern/basket, heldout ribbon/kite; B train candle/bottle, heldout ticket/jacket. No learned vocabulary in two fresh controls, native exception, exact restore; neither is a failed scored EOS decision.

## Native results

- 30/30 actual training component-to-SLL score/credit receipts matched full ordered finite score vectors, matching actual cortical output and native outstanding prediction receipt. 28 scored updates, two genuine eventless terminal positions (both CONTINUE EOS in wave 3), no unmatched components. Actual train receipts plus rank metrics retained; no loss on those eventless positions. Every scored observation matches native projector linear readout.
- Exact post-train full runtime digest `3fc6c0f60326415b4e335fb4f2461155be09bf6e93ad63a59836a771405906a0`, tick 149. All eight teacher-forced and all 16 independent free runs restore identical digest. No state transferred across evaluations.
- All 20 post-train teacher positions were scored, and all 40 actual free decoder calls eventful; 24 selected-path calls and 16 explored but unselected calls. No scored generation eventless or token-budget stops. Fresh no-vocabulary controls retain separate classification.
- At common position 1, all four STOP EOS targets rank 1, both training and both heldout CONTINUE second colors rank 4; EOS wins in all eight. A forced train/heldout score hashes are identical for the same role across lexical variants, so do not count as independent feature-space observations.

| Pair | STOP EOS minus best other | STOP EOS minus expected second color | CONTINUE content minus best competitor | CONTINUE EOS minus second color |
|---|---:|---:|---:|---:|
| Train A | +2.168291 | +3.206263 | -3.116553 | +3.116553 |
| Train B | +1.753609 | +3.031577 | -3.010746 | +3.010746 |
| Heldout A | +2.168291 | +3.206263 | -3.116553 | +3.116553 |
| Heldout B | +1.740860 | +3.028191 | -3.230476 | +3.230476 |

All matched pair denominators eventful; 0/4 matched pairs discriminate opposite raw targets via positive margin. Teacher EOS after forced second color is not free completion. No release-adaptation or recovery adjustment was tuned.

| Free decoded classification | Train greedy | Heldout greedy | Train beam | Heldout beam |
|---|---:|---:|---:|---:|
| Correct content then EOS | 0/4 | 0/4 | 2/4 | 2/4 |
| Immediate EOS | 4/4 | 4/4 | 0/4 | 0/4 |
| Premature EOS after correct first color | 0/4 | 0/4 | 2/4 | 2/4 |
| Other, eventless, or budget | 0/4 | 0/4 | 0/4 | 0/4 |

All greedy paths selected EOS immediately, 0/4 strict train gate, no qualification. Beam selected [4077,50256] for A or [10912,50256] for B in **both** roles (STOP exact; CONTINUE premature). 0/4 beam matched pairs both exact. Raw selected log-probabilities match actual VTE sequence normalization and selected combined score trajectory, not mere presence of EOS somewhere in beam exploration. Combined SON+native sequence score selected first-color path over immediate EOS in beam; semantic instruction distinction still failed. This is a bounded counterexample to assuming single-token EOS success or beam success is semantic termination, not causal proof of an architecture-wide EOS prior mechanism.

## Limits and next step

No learned-quality checkpoint, multiple seeds, long training, length-regime generalization, memory/causal ablation, or physical hardware were tested. Same colors and query templates across heldout restrict independence. Teacher and free release/recovery differ by preregistered protocol, so their margins are not a controlled estimate of these switches. No forced target used for free generation. No default change. Future experiment: only after fresh acquisition of correct content and both local targets, use independent unseen color/distractor/length families plus separately restored causal context and native credit ablation; retain immediate/premature/eventless categories, reject path-only success. Do not repair by modifying EOS scores or length penalty based on this panel.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python reports/research/native_validation_roadmap/semantic_stop/probe.py \
  --source /path/to/clean/pinned/lane1beta --assets /path/to/public/asset/root > run.jsonl
python reports/research/native_validation_roadmap/semantic_stop/test_probe.py run.jsonl
# Or replay checked-in receipts:
python reports/research/native_validation_roadmap/semantic_stop/test_probe.py \
  reports/research/native_validation_roadmap/semantic_stop/{training_receipts,train_eval_receipts,heldout_eval_receipts}.jsonl
```

Source imports repository's existing actual native probe helpers; use the pinned original source as argument, whose runtime digest and assets must match. Observed exit 0, 113.3185 s wall (cap under 360s), peak RSS 862040 KiB. 11 synthetic classification/rejection subchecks (2 unit tests), 70 native receipt cross-checks including VTE normalization. These checks verify diagnostic receipt integrity, not learned semantic success. No full CI run; report-only commit [skip ci]. Probe SHA256 `2c77dc66f543b0456de6d22f56f4749813147220f26a2f796d9a00fc208ad933`.
