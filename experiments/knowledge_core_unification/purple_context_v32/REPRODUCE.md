Use P19 pinned public native source/dependencies/BPE plus P27.
```sh
for credit in stock dose; do
 python run.py --seed 2963 --route context --credit "$credit" --repo "$REPO" --assets "$ASSETS" --out "raw/2963_context_${credit}_A144.json"
done
python audit.py raw/*A144.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
```
For exact A72 references first reproduce P19 matched arms.
