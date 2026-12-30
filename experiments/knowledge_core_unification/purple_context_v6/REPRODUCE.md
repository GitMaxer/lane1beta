# P06 replay
Exact P04/P03/P02 and P01 dependency pins plus same public tokenizer
assets and runtime receiver. See ../purple_context_v4/REPRODUCE.md.
P04b full-window seed4063 replay file is generated locally by its runner:
```sh
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
python ../purple_context_v4/window_probe.py --seed 4063 --mode full --assets "$ASSETS" --out raw_reproduced/prior.json
for mode in hard margin dose; do
 python run.py --mode "$mode" --prior raw_reproduced/prior.json --assets "$ASSETS" --out "raw_reproduced/$mode.json"
done
python audit.py raw_reproduced --prior raw_reproduced/prior.json --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_PRIOR=raw_reproduced/prior.json PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit test_margin
```
Raw internal receipts remain local. Reproduce in compatible pinned runtime;
runner checks full-vocab native provenance, detached audit verifies
canonical prior actual receipts, new training chronology, labels, event
and EOS outcomes, norm/leverage algebra, and validates scalar accounting.
