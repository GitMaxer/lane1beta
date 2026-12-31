# P08 reproduce
Exact P01–P04 dependency and runtime pins, PyTorch 2.9.1 CPU, public
tokenizer assets. From this directory:
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
for seed in 4101 4103; do
 for mode in hard dose; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit
```
Original internal read/state/owner receipts retained local only. Code
recreates actual matched learning from pristine deterministic seed and
verifies provenance; detached audit verifies strict gates, full matched
A canonical receipts and B actual eventful+EOS outcomes.
