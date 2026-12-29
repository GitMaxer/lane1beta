# P10 reproduce
Use P07 exact dependencies and prior generated local centered datasets.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p07/raw_reproduced
mkdir -p raw_reproduced
for seed in 4091 4093; do
 for mode in fixed recenter novel; do
  python run.py --seed "$seed" --mode "$mode" --prior "$PRIOR/${seed}_center.json" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --prior "$PRIOR" --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Original native internal receipts kept local; report scalar counts and
exact equality independently from actual outputs. Read-scope code
asserts current source, exact original anchor/selected object and
physical readout, plus no owner write on centroid-only change.
