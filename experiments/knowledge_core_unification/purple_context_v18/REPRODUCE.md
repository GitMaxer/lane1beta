# Reproduce P18
Use full-vocabulary public GPT-2 assets and pinned native source
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71
(see P08/P13). Actual CPU Torch 2.9.1. No private model checkpoint.
With exact P01–P04 dependency directories on PYTHONPATH:
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/local/4103_hard.json
python ../purple_context_v8/run.py --seed 4103 --mode hard --assets "$ASSETS" --out "$PRIOR"
mkdir -p raw_reproduced
python run.py --seed 4103 --assets "$ASSETS" --prior "$PRIOR" --out raw_reproduced/replay.json
python audit.py raw_reproduced/replay.json --prior "$PRIOR" --out summary_reproduced.json
python -m unittest -v test_audit test_probe
```
Only aggregate results and experiment code are publishable; actual
internal owner/state/frame/read digests and complete native receipts
stay local. The exposed seed was selected for mechanistic attribution
following the prior P08/P13 observation, not statistical replication.
A source sync merged the two nonoverlapping common commits into Purple;
the source receiver pin remains the same. The source-only donor
route is not proof of the common qualified native writer preflight.
