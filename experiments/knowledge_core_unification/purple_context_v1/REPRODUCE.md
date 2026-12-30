# Reproduce Purple P01
No native/default runtime changes. This is a separate source-only read pilot,
not learned acquisition. No secrets, private checkpoint, or GPU.
Pinned local CPU runtime source commit 4aa429014f4a06ddc96b5140081389e98d477b6b,
aggregate 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71.
PyTorch 2.9.1+cpu, NumPy/SciPy available, one thread/seed. Public GPT2
vocab and merges at ASSETS/data/gpt2, exact SHA checked by run.py.

The current common multidimensional tip 29fd5f2e has context_transport but
not its pole_reader/role_source_panel dependencies. DEPS.json pins those two
modules from the sibling 6477df1 commit and four other modules from 29fd5f2e.
Do not merge the sibling history indiscriminately. prepare_dependencies.py
extracts exact blobs from an authorized LOCAL clone with both commit objects.
It verifies Git blob SHA-1 and file SHA-256 before writing to an isolated
directory, refuses changed existing copies, never fetches or updates refs.
No use of the missing stable controller: this separate harness uses the exact
native scoped writer + reader and pinned mix_native primitive, with an explicit
source-only stable coordinate and separate actual partner direction.

From this directory (provide external pinned source and assets paths):
```sh
python prepare_dependencies.py --repo /path/to/authorized/repo --dest /tmp/purple-deps
export PYTHONPATH="/tmp/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p raw_reproduced
python run.py --seed 4011 --assets /path/to/assets --out raw_reproduced/4011.json
python run.py --seed 4013 --assets /path/to/assets --out raw_reproduced/4013.json
python audit.py raw_reproduced --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced python -m unittest -v test_audit.py
```
Wall timing is not part of physical parity and raw file SHA changes with time.
The 50,257 FP32 logits are independently compared to the exact actual read×W
on every decision; local compact receipts contain their complete byte SHA, not raw score tensor
payloads. Raw compact owner/vector/frame receipts remain local; published
summary contains only aggregate and boolean contrast metrics, raw evidence
file hashes, and scalar distances. Captured vectors are typed digest rechecked
from their FP32 values in audit.py; per-frame physical hashes are live native
observations, not independently reconstructed full frame tensors.
