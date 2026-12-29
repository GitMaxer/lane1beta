# P09 reproduce
Exact P05 common source dependencies and P01–P04 runtime receiver/public
GPT2 pins; P07 contrast source. From this directory:
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
for seed in 4111 4113; do
 for mode in raw center sham; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Only safe aggregate scalar geometry and verified native outcomes.
Original internal receipts stay local; runner rechecks full native
readout and source provenance; audit independently verifies labels,
six-case held panel, chronology, credit bounds and actual EOS.
