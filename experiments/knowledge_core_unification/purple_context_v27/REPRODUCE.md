Use P19 exact common receiver/dependencies and public BPE assets.
```sh
python run.py --seed 2963 --route context --repo "$REPO" --assets "$ASSETS" --out raw/bound.json
python -m unittest -v test_bound
```
Compare with exact P19 raw context-hard through variant_audit.py
--exact-waves 3. No internal state/weights published.
