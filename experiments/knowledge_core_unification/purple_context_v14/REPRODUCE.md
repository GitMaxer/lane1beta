# P14 reproduce
Exact P10/P07/P05 source dependencies and P01–P04 native receiver/BPE
pins. Recreate local P07 centered seed4091 first.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p07/raw_reproduced/4091_center.json
mkdir -p raw_reproduced
python run.py --seed 4091 --mode profile --prior "$PRIOR" --assets "$ASSETS" --out raw_reproduced/4091_profile.json
python audit.py raw_reproduced/4091_profile.json --assets "$ASSETS" --prior "$PRIOR" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Profile internal snapshot digests computed and compared in memory.
Only changed public source field names and scalar counts retained
for publication, not raw digests, cache contents or state tensors.
