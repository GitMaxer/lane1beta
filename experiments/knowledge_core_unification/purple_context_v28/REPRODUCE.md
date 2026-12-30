Use P19 exact common receiver/dependency source and P27 hardened
scope. Run both fixed seeds, true/sham:
```sh
for seed in 2963 2971; do
 for arm in true sham; do
  python run.py --seed "$seed" --route context --arm "$arm" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${arm}.json"
 done
done
python -m unittest -v test_contrast
```
Compare same-seed P19 context-stock with variant_audit.py
--exact-waves 1. Aggregate actual peer metric records locally.
