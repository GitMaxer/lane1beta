Use P19, P27, P28, P29 exact common pinned helpers and public BPE.
```sh
for arm in true dose; do
 python run.py --seed 2963 --route context --arm "$arm" --repo "$REPO" --assets "$ASSETS" --out "raw/${arm}.json"
done
python audit.py raw/*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_compensation
```
Only safe aggregate actual native credit results published.
