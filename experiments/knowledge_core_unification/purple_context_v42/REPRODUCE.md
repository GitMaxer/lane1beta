Use P19 pinned public native runtime, full public BPE, P27 and
exact P37/P38 reference replays.
```sh
for seed in 2963 2971; do
 python run.py --seed "$seed" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_dose.json"
done
python run.py --seed 2971 --credit stock --repo "$REPO" --assets "$ASSETS" --out raw/2971_stock.json
python run.py --seed 2963 --credit stock --repo "$REPO" --assets "$ASSETS" --out raw/2963_stock.json
python qualification.py raw/2963_dose.json raw/2971_dose.json raw/2971_stock.json raw/2963_stock.json --out summary_reproduced.json
python -m unittest -v test_native_cap
```
Only safe aggregates are distributed; owner/score/teacher receipts
must be generated and independently checked in local replay.
