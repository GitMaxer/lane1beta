Use P19 pinned source and public BPE, P27 and P26/P30 reference runs.
```sh
for seed in 2963 2971; do
 python run.py --seed "$seed" --route context --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_context_interleave_mature.json"
done
python run.py --seed 2971 --route fact --repo "$REPO" --assets "$ASSETS" --out raw/2971_fact_interleave_mature.json
python audit.py raw/*_interleave_mature.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
```
