# Reproduce P05
Follow P01 and P04 exact dependency and public BPE pins. On a receiver
checkout containing the shared pinned Git objects, from this directory
extract the two shared source files without changing branch or runtime:
```sh
mkdir -p deps
PIN=7f2f63349d0a348148ecf42826e6daf2cab6f6e3
git show "$PIN:experiments/knowledge_core_unification/relation_panel/panel.py" > deps/panel.py
git show "$PIN:experiments/knowledge_core_unification/relation_fact_proposal/proposal.py" > deps/proposal.py
sha256sum deps/*.py # compare exact DEPS.json
export PYTHONPATH="/path/to/purple-deps:/path/to/receiver-checkout"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS=/path/to/public-tokenizer-assets
mkdir -p raw_reproduced
python run.py --seed 4071 --mode compensated --window full --assets "$ASSETS" --out raw_reproduced/smoke.json --smoke
for seed in 4071 4073; do
 for mode in stock projection compensated; do
  python run.py --seed "$seed" --mode "$mode" --window full --assets "$ASSETS" --out "raw_reproduced/${seed}_${mode}.json"
 done
done
python audit.py raw_reproduced --assets "$ASSETS" --out summary_reproduced.json
PURPLE_RAW_DIR=raw_reproduced PURPLE_ASSETS="$ASSETS" python -m unittest -v test_audit.py
```
Original raw state hashes, scores, internal model traces and arrays remain
local. The runner asserts physical provenance and full vocabulary score
equality, detached audit checks chronology, declared correct answer,
event/stop decisions, source lease constraints and update bounds.
