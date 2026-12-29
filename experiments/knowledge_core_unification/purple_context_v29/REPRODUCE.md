Use exact P19 common deps/receiver/public BPE and hardened P27
native teacher scope. Both fixed candidate arms:
```sh
for arm in true sham; do
 python run.py --seed 2963 --route context --arm "$arm" --repo "$REPO" --assets "$ASSETS" --out "raw/${arm}.json"
done
python -m unittest -v test_precondition
```
Compare P19 context-stock with variant_audit.py --exact-waves 1.
Actual covariance read arrays stay local; summary scalars only.
