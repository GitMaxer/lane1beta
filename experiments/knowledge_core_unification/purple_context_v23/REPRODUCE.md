Use exact P19 common dependencies and pinned receiver/public BPE.
```sh
for seed in 2963 2971; do
 for route in context fact; do
  python run.py --seed "$seed" --route "$route" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${route}_joint.json"
 done
done
python -m unittest -v test_bundle
```
Compare with P19's variant_audit.py requiring --exact-waves 1
against same-seed and route hard reference; summary contains only
aggregate verified outcomes, actual source/teacher/read data local.
