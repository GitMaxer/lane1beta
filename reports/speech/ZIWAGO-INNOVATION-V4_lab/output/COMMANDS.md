# Reproduction record — V4

All commands below were run in the V4 laboratory copy. Heavy/tensor checks used `tools/limited_run.py`; no production command, model launcher, or checkpoint load was performed. The exact numerical caps and observed peaks are also preserved in the adjacent `*_limited.log` files.

```powershell
$env:ASTRA_ROOT = 'C:\Users\yarma\Desktop\Ziwago18\reports\speech\ZIWAGO-INNOVATION-V2_lab'
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m unittest -v
python -B experiments.py $env:ASTRA_ROOT | Out-File -Encoding utf8 output\synthetic_repro.json
python -B select_train.py 'C:\Users\yarma\Desktop\Ziwago18\reports\speech\ZIWAGO-INNOVATION-V2_lab\output' state
python -B train_sweep.py $env:ASTRA_ROOT <four selected TRAIN capture paths> | Out-File -Encoding utf8 output\cv.json
python -B train_sweep.py --prep $env:ASTRA_ROOT <same four TRAIN capture paths> | Out-File -Encoding utf8 output\prep.json
python -B verify_window_reference.py $env:ASTRA_ROOT | Out-File -Encoding utf8 output\quadratic_reference.json
python -B audit_preparation_boundary.py $env:ASTRA_ROOT | Out-File -Encoding utf8 output\preparation_boundary_detailed.json
python -B analyze_v4.py --streaming $env:ASTRA_ROOT | Out-File -Encoding utf8 output\independent_rescore.json
python -B audit_representation_capacity.py $env:ASTRA_ROOT | Out-File -Encoding utf8 output\representation_capacity.json
python tools/limited_run.py --ram-pct 35 --cpu-pct 30 --log reports/speech/ZIWAGO-INNOVATION-V4_lab/output/finalize_limited.log -- python reports/speech/ZIWAGO-INNOVATION-V4_lab/finalize_v4.py
```

The four selected source captures are listed in `train_job_paths.txt` and are from V2 slots `002`, `004`, `006`, and `008` (seeds `20264000–20264003`). `train_sweep.py` used grouped family-held-out CV, all classes, and the package’s fixed `lambda=0.001`; no DEV-driven parameter selection was performed.

Protected limited checks:

| Check | RAM cap | Peak | CPU cap | Result |
|---|---:|---:|---:|---|
| Tensor/VJP/mock bridge | 2.57 GB | 1.58 GB | 40% | 63 checks passed |
| Streaming analysis and independent rescore | 1.97 GB | 1.56 GB | 40% | PASS, 56 exact replay matches |
| Representation-capacity trace | 2.47 GB | 1.04 GB | 40% | PASS, 4 seeds |
| Detailed preparation-boundary trace | 1.82 GB | 0.58 GB | 40% | PASS, 4 seeds |

The initial non-streaming analyzer reached its 1.70 GB RAM cap and failed while materializing a capture. Its log is retained; the successful streaming analyzer replaced it without changing source data. Packaging ran under `limited_run.py` at a 2.79 GB RAM cap and 30% CPU cap (0.01 GB peak). No model invocation was made, so no model slot was consumed.
