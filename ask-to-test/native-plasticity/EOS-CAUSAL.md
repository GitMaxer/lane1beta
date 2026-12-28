# EOS-column intervention reproduces readout-mediated retention collapse

Follow-up to [full-vocabulary native A→B retention](README.md), same tiny native 4×256 panel and seeds71/101, pinned `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`, complete 50,257 candidate inventory. Fit A with published source-sphere method, perform actual native spiking+hippocampus B wave, then evaluate on the fixed post-B owner. The single-column intervention is diagnostic only: no forced stop, masking, restricted candidates, retraining, source or production changes.

## Competing causal hypotheses

- If learned A representation were erased, restoring EOS alone should not recover A.
- If EOS-column alteration causes the collapse, restoring only the old EOS column in actual post-B W should rescue A, and inserting only the new EOS column into old A W should restore premature EOS.

Each swap uses `copy_` of exactly one column (or its complement); all other post-B physiological and memory state is held exactly constant *within seed/run* by byte-digest checks. First physical event feature hash is checked independent of subsequent differing output trajectories. All native W, E, T, Mesh and core-weight digests match the preceding independent reruns, along with clock and training scalar receipts. Cross-run whole-state digests are not equal after B, and are not claimed identical; the source records wall-time provenance in training (`flat.py:4374`).

## Source mechanism

The native training route [appends EOS on each final pair](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/organism/flat.py#L4411) and calls the real [spiking learning method](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/organism/flat.py#L4455). The default SGD readout uses a rank-one update [`_update_projector`](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/cortex/spiking_language.py#L45-L94). EOS is a shared positive target across all four training pairs, while individual B color columns each receive two targets. Existing RMSProp implementation is an explicit option for per-column balancing; its effect is **not** established by this study. No change to native defaults proposed without a native continued-learning ablation, across seeds and sizes and with true novel B transfer intact.

| Seed | EOS norm old → new | EOS Δnorm | old A-content Δnorm (max) | B-content Δnorm (range) | other columns Δnorm (max) |
|---|---:|---:|---:|---:|---:|
| 71 | 1.0000 → 1.7759 | .9715 | .000096 | .5205–.5338 | .000044 |
| 101 | 1.0000 → 1.8171 | .9885 | .000099 | .5140–.5438 | .000045 |

EOS has much larger update than either new content column; both prior A content columns are nearly unchanged. This establishes where the effect resides, not yet that norm alone is causal rather than orientation plus strength.

## Reproduction

```bash
export PYTHONPATH=/path/to/pinned/source
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 71 101; do
 python ask-to-test/baseline/linux_guard.py python \
   ask-to-test/native-plasticity/native_full_vocab_eos_causal.py --assets /path/to/public/assets --seed "$seed"
done
python ask-to-test/native-plasticity/analyze_eos.py
```

[Raw 71](eos-causal-seed71.jsonl.gz), [raw 101](eos-causal-seed101.jsonl.gz), [recomputed counts/feature matches](eos-causal-summary.json).

## Completed two-seed results

| Condition, same post-B physical owner per seed | Exact A | Previously acquired A retained | B exact | Immediate EOS A+B |
|---|---:|---:|---:|---:|
| Actual native post-B W | 0/12 | 0/11 | 0/12 | 24/24 |
| Original A W, diagnostic | 12/12 | 11/11 | not tested | 0/12 A |
| Actual post-B W with **only old EOS column** | 12/12 | 11/11 | 0/12 | 0/24 |
| Old A W with **only new EOS column** | 0/12 | 0/11 | 0/12 | 24/24 |

First-event feature SHA matches actual native post-B in all 60 matched first decisions across intervention arms (6+12+12 per seed). Median first A target margin moves from −.699/−.720 to +.287/+.270 when replacing EOS alone, nearly the same as replacing the entire projector. With the new EOS column alone the margins return to −.699/−.720. Both runs exit0 (peak 1219.9/1081.7 MiB), restore final actual post-B full state exactly. The old EOS swap recovers every previously observed A response and additionally one formerly non-exact A; it does not establish B acquisition (2/12 first-target correct, 0/12 complete exact). Some B outputs repeat a label when premature EOS is removed.

**Causal conclusion, bounded to this experiment:** the changed EOS weight column is sufficient to recreate and necessary for the observed premature-stop/retention collapse on the measured post-B owner. The prior physical A representation remains able to drive correct free responses. This is a causal localization, not a deployment fix; suppressing EOS or normalizing all columns blindly could create failure to terminate and still leave B unlearned. Next separate diagnostic: isolate EOS norm vs orientation; then prospective actual native training using existing per-column balanced optimizer against default SGD, with A retention, B acquisition, valid EOS, repetition and full-vocabulary rank measured jointly.

**Completed follow-up:** [norm/direction decomposition](EOS-GEOMETRY.md) independently repeated on seeds71/101. Norm-only restoration recovers 12/12 A first tokens but only 4/12 correct completed responses; 8/12 repeat until budget. Enlarged norm with old direction recreates 24/24 premature EOS. Joint prior norm/direction remains the diagnostic 12/12 exact rescue; B remains unlearned.
