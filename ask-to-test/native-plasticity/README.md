# Actual native B plasticity AFTER full-vocabulary acquired A: premature EOS collapse

Exact pinned published source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844). CPU native Flat 4×256, seeds71 and101, public GPT-2 complete 50,257 candidate inventory retained throughout, no forced output, private corpus, master checkpoint or production change. Use published actual native capture/free and source-sphere CE on original initialized W (supported target columns optimized within the original norm; all unsupported competitors frozen). Same tiny lexical panel (4 A train/2 heldout, 4 B train/2 heldout), words given in sensory prompts. Not generalized language. Real native B-only train_wave_with_neuromodulator_reward with spiking+hippocampus modules, four B train pairs, actual physical learning; no readout substitute during B wave.

## Why this full-vocabulary control matters

First exploratory 16×1024 five-candidate A prefit acquired 8/8 A (seed71). On entering actual native B wave, source explicitly calls ensure_tokens(sorted(self._id_to_token_raw)) ([flat.py:4251](https://github.com/GitMaxer/lane1beta/blob/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844/ziwago/organism/flat.py#L4251)), expanding the five-candidate readout; our assertion of unchanged candidate inventory failed after teaching. Preserved partial and traceback, no retention number inferred from mismatched inventory. Revised protocol first acquires A under exactly the full vocabulary that real native B learning uses.

## Actual independent runs

| Seed | A acquired before B | A exact after native B | B exact after native B | A exact after restoring only previous A W on post-B organism |
|---|---:|---:|---:|---:|
| 71 | 6/6 (2/2 heldout) | 0/6 | 0/6 | 6/6 |
| 101 | 5/6 (1/2 heldout) | 0/6 | 0/6 | 6/6 |
| Combined | 11/12 | 0/12 | 0/12 | 12/12 |

All16 native token updates (8 each seed) eventful; W, mesh vector encoder, temporal encoder, Mesh connection weights, core FF/REC/FB reservoirs, and non-W full-state hashes change during the actual B wave. Nonetheless, after native B **all 24 A/B free responses select EOS immediately** and stop. A correct target first median rank2 (was1) in both seeds; B target median rank4 after B, greatly improved from ~15,963.5 and24,560.5 prior. That is a real change in target ranking, **not learned free B response**. All 11 previously acquired A lost under native B, no eventless rationale for failure.

Causal post-B diagnostic: install the original A W only, keeping exactly the actual post-B non-W physiological/memory owner fixed; all 11 acquired A recovered (indeed 12/12 A now exact), then restore the actual post-native-B W and confirm full runtime SHA matches prior post-B state. Retention failure is therefore **reversibly localized to readout weights on the measured physically changed owner**, not evidence that the earlier physiological representation itself was erased. It does not show that old W always rescues broader knowledge or that physiology is irrelevant. No raw A replay during native B. Actual target rank and margin, physical time, learning receipts, and component hashes available in raw receipts. Crucial next causal test: swap only EOS W column vs complementary content columns on equal post-B state to test whether EOS competition specifically mediates loss, not an external forced termination override.

Both full-vocabulary runs exit0, peak RSS 969–999MiB, no GPU use. No defaults. Actual candidate inventory counts verified before/after B throughout; no output mask. Partial initial five-candidate exploratory failure preserved separately rather than counted as retention.

## Reproduce

From ledger root with exact pinned source and public GPT-2 assets:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 71 101; do
 python ask-to-test/baseline/linux_guard.py python \
   ask-to-test/native-plasticity/native_full_vocab_ab.py --assets /path/to/public/assets --seed "$seed"
done
```

[Independent recomputation](analyze.py), [summary.json](summary.json), [seed71 raw](full-seed71.jsonl.gz), [seed101 raw](full-seed101.jsonl.gz), [initial constrained expansion failure](constrained-expansion-partial.stderr). No whole-organism lifelong or general language claim.
