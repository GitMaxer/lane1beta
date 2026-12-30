Use P19 pinned public native source, full public BPE, P27 and
exact P40/P38 reference replays. The comparator observer is
private Python-frame instrumentation of the exact native
step, not a reconstruction of activity or a production hook.
```sh
for arg in '2963 dose' '2971 dose' '2971 stock'; do
 read seed credit <<< "$arg"
 python run.py --seed "$seed" --credit "$credit" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${credit}.json"
done
python qualification.py raw/2963_dose.json raw/2971_dose.json raw/2971_stock.json --out summary_reproduced.json
python -m unittest -v test_qualification
```
Only safe aggregate scalar statistics distributed; actual state,
full-score and owner receipts stay local.
