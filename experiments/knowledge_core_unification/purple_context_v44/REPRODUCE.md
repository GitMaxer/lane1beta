Use P19 pinned public native runtime, full public BPE, P27 and
P42/P43 pure timing controls. Native training schedule unchanged.
```sh
for seed in 2971 3011; do
 python run.py --seed "$seed" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_stock_mixed.json"
done
python qualification.py raw/2971_stock_mixed.json raw/3011_stock_mixed.json --out summary_reproduced.json
python -m unittest -v test_balance
```
Only safe aggregates are distributed. True native training/read
receipts and source authorities must be verified by local replay.
