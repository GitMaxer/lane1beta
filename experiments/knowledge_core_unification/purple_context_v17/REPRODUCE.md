# P17 reproduce
P09 exact native source, P05/P07 dependencies and P01–P04 runtime/BPE
pins. Recreate local P09 raw and center prior for both seeds.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p09/raw_reproduced
mkdir -p raw_reproduced
for seed in 4111 4113; do
 for mode in raw center; do
  python run.py --seed "$seed" --mode "$mode" --prior "$PRIOR/${seed}_${mode}.json" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --prior "$PRIOR" --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Original internal receipts stay local; native runner verifies
actual matched replay and unchanged owner, audit independently
checks actual outputs and bounded recovery telemetry.
