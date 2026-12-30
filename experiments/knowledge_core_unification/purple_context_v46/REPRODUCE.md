# Reproduce
Use P45's exact native source, pinned common relations and dependencies,
public GPT-2 BPE assets, CPU threads 1, same environment as P19/P42/P43.
```sh
python -m unittest -v test_epistemic
for arm in '2963 dose' '2971 dose' '3011 stock'; do
  set -- $arm
  python run.py --seed "$1" --credit "$2" --repo "$REPO" --assets "$ASSETS" --out "raw/${1}_${2}.json"
done
python qualification.py raw/2963_dose.json raw/2971_dose.json raw/3011_stock.json --out summary.json
```
Prior P45/P43 raw control runs must be available locally for exact replay
verification. Raw arrays, score receipts, owner digests and wave ledgers
remain local; only checked aggregate summary and code are published.
