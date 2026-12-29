Use P19 pinned public native source/dependencies/BPE and P27 hardened scope.
```sh
for seed in 2963 2971; do
 for route in context fact; do
  python run.py --seed "$seed" --route "$route" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${route}.json"
 done
done
python audit.py raw/*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_schedule
```
Actual declared source order verified separately, no held teaching.
