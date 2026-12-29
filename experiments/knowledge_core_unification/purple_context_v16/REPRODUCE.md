# P16 reproduce
Exact P08/P13 native fixtures and P01–P04 dependency/runtime/GPT2 pins.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p08/raw_reproduced/4103_hard.json
mkdir -p raw_reproduced
python run.py --seed 4103 --assets "$ASSETS" --prior "$PRIOR" --out raw_reproduced/4103_local.json
python audit.py raw_reproduced/4103_local.json --assets "$ASSETS" --prior "$PRIOR" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Only disposable local native-state leaf values in memory, no external
checkpoint or raw artifact. Runner checks B clock, phase, projector,
and exact B owner/RNG restoration after each intervention. Detached
audit independently verifies actual output results, complete prior
receipt matching, stage groups and scalar counts.
