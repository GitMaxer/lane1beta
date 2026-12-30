# P13 reproduce
Use P08 exact runtime, source fixtures and independently regenerated
hard seed4103 trajectory. This operates on one disposable initialized
native owner; no external checkpoint or production change.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p08/raw_reproduced/4103_hard.json
mkdir -p raw_reproduced
python run.py --seed 4103 --assets "$ASSETS" --prior "$PRIOR" --out raw_reproduced/4103_cross.json
python audit.py raw_reproduced/4103_cross.json --assets "$ASSETS" --prior "$PRIOR" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Actual tick-root snapshots and projectors exist only in native local
memory; raw internal trace/state receipts stay local. The detached
audit checks matched historical receipts, no inferred correct
answer, full output/physical evidence, restoration flags and count
of extra native recovery windows.
