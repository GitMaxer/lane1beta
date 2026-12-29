# Reproduce Purple P04a/b
Exact previous public source receiver and scoped deps: P01
../purple_context_v1/DEPS.json and REPRODUCE.md. Exact P03 route/geometry from
parent dffed6106255ad4f5408c545b57ec8c6499748a1:
run.py SHA256 1c9e86901e41aaf80c75bc259d20bf5c8079ca8f17c6cdd7ad3a482b1810fc1d,
geometry.py SHA256 1015d2a8435fe79b2f0b329d72efe0b8dc26a6f60cf2d8573c8114e2fe96b265.
Same native source aggregate 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71,
PyTorch 2.9.1+cpu, exact GPT2 source pins. Source-only stable role bank,
no acquired CA3 trace or default promotion. Native local update and
full-window option only on fresh disposable owner.

From this directory with offline exact dependencies:
```sh
export PYTHONPATH="/tmp/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
python -m unittest -v test_credit.py
mkdir -p raw_reproduced window_raw_reproduced
python run.py --seed 4051 --mode compensated --assets "$ASSETS" --out raw_reproduced/smoke.json --smoke
for seed in 4051 4053; do
 for mode in stock projection compensated dose; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit.py
python window_probe.py --seed 4061 --mode recover --assets "$ASSETS" --out window_raw_reproduced/smoke.json --smoke
for seed in 4061 4063; do
 for mode in adaptive full recover; do
  python window_probe.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "window_raw_reproduced/${seed}_${mode}.json"
 done
done
python window_audit.py window_raw_reproduced --assets "$ASSETS" --out window_summary_reproduced.json
```
Only safe aggregate scalar results and reproduction code published. Raw
source/owner/physical frame/weight receipts remain local. Original full
score arrays, read directions, actual per-step W and previous fixed
qualifying read directions are not supplied as artifacts. Actual native
read×W exact checks and native update provenance asserted in the real
runner; detached verifier recomputes labels from pinned GPT2 and declared
synthetic ground truth, chronology/counts/bounded credit/gate consistency.
