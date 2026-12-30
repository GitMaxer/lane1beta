# Reproduce
Use P46's exact pinned native runtime/common relation source and
public GPT-2 BPE assets (P19/P42/P43 setup). CPU threads 1.
```sh
python -m unittest -v test_scout
for arm in '2963 dose' '2971 dose' '3011 stock'; do
  set -- $arm
  python run.py --seed "$1" --credit "$2" --repo "$REPO" --assets "$ASSETS" --out "raw/${1}_${2}.json"
done
python qualification.py raw/2963_dose.json raw/2971_dose.json raw/3011_stock.json --out summary.json
```
Prior P46 raw control runs must be available locally for exact matched
replay verification. Only aggregate summary and code are published.
