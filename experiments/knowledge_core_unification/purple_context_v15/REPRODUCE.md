# P15 reproduce
Use P09 exact source/runtime and prior generated raw and center
reference trajectories, plus P05/P07 dependencies.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
PRIOR=/path/to/p09/raw_reproduced
mkdir -p raw_reproduced
for seed in 4111 4113; do
 for mode in onset continuation; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --prior "$PRIOR" --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR="$PRIOR" PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Only scalar aggregate reports; actual native receipts remain local.
Detached audit checks initial matched actual onset receipts, held
targets, event availability, native credit and EOS.
