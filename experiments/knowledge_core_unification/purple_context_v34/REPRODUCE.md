Use P19 exact common receiver/dependency source, public BPE, and P27
hardened scope.
```sh
for seed in 2963 2971; do
 for policy in freeze content_only; do
  python run.py --seed "$seed" --route context --policy "$policy" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${policy}.json"
 done
done
python audit.py raw/*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_gate
```
Actual encoder gate receipts audited from local native writer ledger.
