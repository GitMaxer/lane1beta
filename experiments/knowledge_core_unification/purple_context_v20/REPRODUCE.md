Use exact P19 common dependencies and runtime; see P19 REPRODUCE.
Run this native script once per route, e.g.
```sh
python run.py --seed 2963 --route context --repo "$REPO" --assets "$ASSETS" --out raw/context.json
python run.py --seed 2963 --route fact --repo "$REPO" --assets "$ASSETS" --out raw/fact.json
python -m unittest -v test_dual
```
Compare with P19's variant_audit.py requiring two exact early
training waves before intervention. Raw internal data local.
