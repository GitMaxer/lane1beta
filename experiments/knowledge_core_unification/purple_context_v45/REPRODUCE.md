Use P19 pinned public native runtime, full public BPE, P27 and
P42 exact six-wave dose references.
```sh
for seed in 2963 2971; do
 python run.py --seed "$seed" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_dose_authority.json"
done
python qualification.py raw/2963_dose_authority.json raw/2971_dose_authority.json --out summary_reproduced.json
python -m unittest -v test_authority
```
Only safe aggregates are distributed. Source and fact permit
status controls attack timing only. Actual teacher, source and
native output receipts must be reproduced locally.
