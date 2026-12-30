Use exact P19 common deps/receiver/public GPT-2 BPE.
```sh
python run.py --seed 2963 --route context --credit stock --repo "$REPO" --assets "$ASSETS" --out raw/2963_context_geometry.json
python run.py --seed 2963 --route fact --credit dose --repo "$REPO" --assets "$ASSETS" --out raw/2963_fact_dose_geometry.json
python run.py --seed 2971 --route context --credit stock --repo "$REPO" --assets "$ASSETS" --out raw/2971_context_geometry.json
python audit.py raw/*geometry.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_geometry
```
Actual first-read arrays kept only local; standard native P19
panel/three-wave raw receipt checks must reproduce exactly.
