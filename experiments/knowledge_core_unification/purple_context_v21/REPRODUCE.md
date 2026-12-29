Use exact P19 common dependencies, runtime, public BPE assets.
```sh
python run.py --seed 2963 --route context --repo "$REPO" --assets "$ASSETS" --out raw/memo.json
python -m unittest -v test_cache
```
Compare to independently executed P19 context-hard via its
variant_audit.py with --exact-waves 3. Native verifier alternates the
order of reference/cache calls; only aggregate timing published.
