Use exact P19 deps/source/BPE and P23, P26 and P27 helper code.
```sh
for seed in 2963 2971; do
 python run.py --seed "$seed" --route context --variant joint --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_context_joint.json"
done
python audit.py raw/*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
```
Composed existing qualified components; actual native A72 done;
no independent additional unit suite or full factorial claim.
