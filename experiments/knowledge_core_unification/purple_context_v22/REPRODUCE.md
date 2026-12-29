Use P19 exact common receiver, helper paths, public full BPE assets.
```sh
for arm in off sham0125 true01875 true065 onset065 continuation065 sham065; do
 python run.py --seed 2963 --arm "$arm" --repo "$REPO" --assets "$ASSETS" --out "raw/2963_${arm}.json"
done
python audit.py raw/2963_*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_phase
```
Raw local actual tensor and native score arrays are not published.
