# P12 reproduce
Use P09/P07/P05 exact source dependencies, P01–P04 native runtime and
public GPT2 pins. From this directory:
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
for seed in 4131 4133; do
 for mode in raw center half ridge; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit test_conditioning
```
Only safe scalar source angle/eigenvalue and actual native outcome
aggregates; model/owner internal receipts remain local. The detached
audit validates direct labels and true learned EOS; synthetic
conditioning tests check spectrum, rank, determinism and block norm.
