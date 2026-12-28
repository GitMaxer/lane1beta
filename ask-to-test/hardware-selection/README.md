# Issue #22 — CPU vs Tesla T4 native selection, 3 / 17 / full vocabulary

Independent request [8133265749](https://github.com/GitMaxer/lane1beta/issues/22#issuecomment-8133265749), direction 2. Source [a1666d01d7dfccb0d9ec6ebb15177b300e8a4844](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844) exact checkout on one authorized free Colab Tesla T4 runtime, same host CPU (CPU model not captured), torch 2.14.1+cu130 Python3.13.18, seed173, 4×256 native Flat, public real BPE files with verified official SHA. No checkpoint/private corpus or forced output, no training or G3. Three bounded inventories: red/blue/EOS, 16 actual single-BPE words plus EOS, and all 50,257 GPT-2 BPE candidates. Three original prompts, real native greedy max2, recovery cap1, spontaneous initialization and natural margins. CPU owner initialized once per inventory and moved to CUDA after exact per-prompt CPU rollback; no independent random CUDA init. Native stochastic=False, TF32 disabled. Confirmed exact W projector and each column's FF/REC/FB slow/fast reservoirs/masks SHA across device transport. Entire runtime SHA differs on CUDA in all three cases; no claim that all owner state or dtypes across all other fields are identical. Same owner device restore exact each arm.

PV rules: current stock topk binary tie policy vs deterministic same stable descending argsort on both devices, one disposable exact source predicate substitution, no altered PV gain. On this particular small panel, stock vs stable yields identical raw score hashes and raster hashes on each device (6/6 positions each inventory/device). This is a conducted same-rule control that does **not** excite a policy difference in this fixture; it does not establish a general solution to PV tie divergence. Prior full-geometry forced stimulus results remain separate.

| Inventory | Policy | Matched eventful prefix positions | Changed winner | Max absolute raw score Δ | Closest margin | Free sequences matched |
|---|---|---:|---:|---:|---:|---:|
| 3 | stock / stable each | 6/6 | 0/6 | 5.96e-8 | .0281763 | 3/3 |
| 17 | stock / stable each | 6/6 | 0/6 | 5.96e-8 | 4.57764e-5 | 3/3 |
| 50,257 | stock / stable each | 6/6 | 0/6 | 1.78814e-7 | .00059849 | 3/3 |

Total 36 matched CPU/T4 positions across both policies (correlated, same prompts); 0 winner changes, no one-sided event, 18/18 exact committed sequences + finish. Every raw score tensor and native feature SHA differs across CPU/GPU (0/36 bit exact), but margin remains larger than twice the measured score difference in all positions. Stock & stable per inventory: raster exact 3/6 each, mesh exact 6/6 (3 candidates) or 3/6 (17/full); no physical equivalence claim. 17-candidate near-tie is naturally close but still much greater than absolute numerical difference. Full vocabulary output records the actual top5, raw SHA, complete paired max/mean score differences and full actual selected response, not a truncated fabricated raw vector; all 3/17-score arrays recorded. All comparisons matched native token prefix and position. Actual full-state rollback, recorded event support and W checks; no general reproducibility claim and no training.

All three guard processes exit0, no truncation. Peak process RSS 1705–1792MiB, measured CUDA peak on stable 101.1/101.1/200.6MiB. Disposal verified, zero active runtimes, no paid resources, one allocation. **Outcome: bounded selection parity reproduced in this native panel, prior hardware-dependent physical divergence not eliminated or claimed absent.** This does not reproduce prior near-boundary winner flips under forced physiology; those controlled results apply to different data/geometry.

## Reproduce

From a clean source checkout at the exact pin, with official public BPE assets and an already-authorized CUDA host:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for inv in 3 17 full; do
  python native_cpu_cuda_selection.py --assets /path/to/public/assets \
    --inventory "$inv" --seed 173 --zones 4 --width 256 --device both
done
```

[Summary](summary.json), [3](t4-3.jsonl), [17](t4-17.jsonl), [full](t4-full.jsonl), [verified setup](colab-setup.log). No secret credentials, private corpus, or production source changes. Guarded execution sequential per inventory, 210s wall and min(65% available RAM, 5.5GiB) process cap on separate free Colab machine.

**Follow-up clarification:** `pyr.cfg.stochastic=False` disables OU innovations, but `column.py:863` still performs chemically gated background Bernoulli draws; device-specific owned RNG streams are not matched by seed alone. The raw physical divergence cannot be exclusively attributed to numerical rounding. See [matched-draw source audit and queued experiment](MATCHED-DRAWS-NEXT.md). Reported winner counts are unchanged.
