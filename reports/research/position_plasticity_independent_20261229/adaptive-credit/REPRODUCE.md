# Reproduction (research-only CPU)
Use existing pinned independent workspace [instructions](../pilot-complete/REPRODUCE.md) with historical native source 4aa429014f4a06ddc96b5140081389e98d477b6b, public GPT2 assets and CPU torch2.9.1+cpu. Current main package correspondence is documented separately. Place adaptive_credit.py, adaptive_credit_fast.py and their tests alongside independent_run.py and absolute_onset.py in independent_protocol/. Use previous original stock raw receipts (reconstructible via original independent pilot); these are exposed 302/304, not reserved independent extension.

```bash
source independent_protocol/env.sh
mkdir -p adaptive_credit
python -m unittest -v independent_protocol/test_adaptive_credit.py independent_protocol/test_adaptive_credit_fast.py
for seed in 302 304; do
 python -u independent_protocol/adaptive_credit.py --assets /path/to/assets --raw raw --out adaptive_credit --seed "$seed" --mode adaptive
 python -u independent_protocol/adaptive_credit.py --assets /path/to/assets --raw raw --out adaptive_credit --seed "$seed" --mode shift
 python -u independent_protocol/adaptive_credit_fast.py --assets /path/to/assets --raw raw --out adaptive_credit --seed "$seed" --mode fast
 python -u independent_protocol/adaptive_credit_fast.py --assets /path/to/assets --raw raw --out adaptive_credit --seed "$seed" --mode fastshift
done
python adaptive_credit/summary.py --dir adaptive_credit --all
(cd adaptive_credit && python -m unittest -v test_summary.py)
```
Only exact training prompts/empty-history teacher feedback controls future shares. The alternate histories and free responses are evaluation only. Actual physical event ownership is process-local native callback with correct order, phase and writer identity checks, not a production DHT ownership/security boundary. No runtime source file is modified. Tests are focused, not full CI. Full transparent scalar receipts are split into metadata, events, trace and snapshots, no raw W tensors or population vectors. Exact raw JSON reconstruction by key order and SHA using join_receipts.py.
