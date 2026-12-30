Use P19 exact common dependencies/source and public BPE.
```sh
for seed in 2963 2971; do
 for policy in adaptive fixed; do
  python run.py --seed "$seed" --route context --policy "$policy" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_context_${policy}.json"
 done
done
python -m unittest -v test_mature
```
Compare with P19's variant_audit.py --exact-waves 0; aggregate
STOP flags and norms from actual local credit records, no raw state
or training reads published.
