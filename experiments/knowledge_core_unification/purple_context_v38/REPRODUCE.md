Use P19 pinned public native source, dependencies, BPE and P27
hardened teacher scope. Independently reproduce P19 seed2971
context stock/dose and P32 seed2963 context-stock first.
```sh
for credit in stock dose; do
 python run.py --seed 2971 --credit "$credit" --repo "$REPO" --assets "$ASSETS" --out "raw/2971_${credit}.json"
done
python run.py --seed 2963 --credit stock --repo "$REPO" --assets "$ASSETS" --out raw/2963_stock.json
python qualification.py raw/2971_stock.json raw/2971_dose.json raw/2963_stock.json --out summary_reproduced.json
python -m unittest -v test_qualification
```
Only reproducible aggregate output is public. Native owner, score
and teacher receipts are checked locally but not distributed.
