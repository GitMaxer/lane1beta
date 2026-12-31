# Reproduce Purple P03 physical factorization
Uses the exact public native receiver and original scoped dependency blobs
from P01 (`../purple_context_v1/DEPS.json` and REPRODUCE.md), and committed
P02 instrumented scoped route `../purple_context_v2/run.py` from parent
94a719eb01b1f817e7612d328b28df830bb57316
(SHA-256 63011c6f11b8861e1f9e38a0cffbb5bfd3b584a12ed36f975e33c2264f75cdc1).
The P02 route still performs exact source admission, native token forward,
native local teaching, native free decoding and all rollback/score checks.
P03's pure geometry transform is active only inside that existing same
physical seam on a disposable process; no runtime source or defaults change.
PyTorch 2.9.1+cpu, 4×256 native Flat, full original GPT2 BPE exact source pin.

From this directory, prepare local exact dependencies as P01 documents.
```sh
export PYTHONPATH="/tmp/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
sha256sum ../purple_context_v2/run.py
python -m unittest -v test_geometry.py
mkdir -p raw_reproduced
python run.py --seed 4031 --mode joint --assets "$ASSETS" --out raw_reproduced/smoke.json --smoke
for seed in 4031 4033; do
 for mode in legacy context position joint sham; do
  python run.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit.py
```

All native raw per-case receipts and model-state fingerprints stay local. Only
aggregate scalar metrics, counts, source pins, and code are published. Actual
same-owner full state/W/bank/RNG/clock restoration asserted by P02 entry;
actual native score equality read×W over all 50,257 tokens asserted before
measurements. Target and comparison scores are measured *after* original
native forward, never used to shape geometry or choose emitted results.
Independent audit recomputes fixture target IDs and rank/margin consistency
from local data, validates native receipt chronology, matched fixed
schedule and acquired gate; it cannot regenerate actual score arrays
without running the real native receiver. No GPU or production integration.

## P03b independent credit follow-up
Run separate fresh native joint-geometry owners; training-only protection
bank never enters inference. Three arms use original native SGD rank-one
update function under exact owner/zero-decay checks. The projected residual
or per-owner norm-matched scale modifies only the native feature argument;
other physiology credit unchanged. No raw model state published.
```sh
python -m unittest -v test_credit.py
mkdir -p credit_raw_reproduced
for seed in 4041 4043; do
 for mode in stock projection dose; do
  python credit_probe.py --seed "$seed" --mode "$mode" --assets "$ASSETS" --out "credit_raw_reproduced/${seed}_${mode}.json"
 done
done
python credit_audit.py credit_raw_reproduced --assets "$ASSETS" --out credit_summary_reproduced.json
PURPLE_CREDIT_RAW_DIR=credit_raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_credit_audit.py
```
