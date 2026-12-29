# P07 reproduce
Use P05 exact pinned shared dependencies under ../purple_context_v5/deps,
P01–P04 runtime receiver/public GPT2 and exact CPU package pins.
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
python run.py --seed 4091 --mode center --assets "$ASSETS" --out raw_reproduced/smoke.json --smoke
for seed in 4091 4093; do
 for mode in raw center sham; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit test_geometry
```
Only scalar aggregates and reproducibility code published. Native full
score/provenance checks occur in runner; detached audit verifies strict
gate, bounded local credit, stable source row, independent labels,
eventful emitted target and actual native EOS.
