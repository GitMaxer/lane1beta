Use P19 pinned dependencies, P27 actual private teacher scope,
P28 source-bound peer geometry and public BPE assets.
```sh
for arm in error combined; do
 python run.py --seed 2963 --route context --arm "$arm" --repo "$REPO" --assets "$ASSETS" --out "raw/${arm}.json"
done
python -m unittest -v test_rival
```
Compare P19 context-stock with variant_audit.py --exact-waves 1.
Teacher/peer IDs remain internal training-only records.
