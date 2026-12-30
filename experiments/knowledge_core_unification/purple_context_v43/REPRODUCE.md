Use P19 pinned public native runtime, full public BPE, P27 and
P42 original matched references. All inputs are declared by
the source fixture; no private or trained checkpoint required.
```sh
for arg in '2963 dose 4' '2971 dose 4' '2963 stock 4' '2971 stock 4' '3011 stock 4' '3011 stock 20'; do
 read seed credit cap <<< "$arg"
 python run.py --seed "$seed" --credit "$credit" --train-cap "$cap" --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${credit}_train${cap}.json"
done
python qualification.py raw/2963_dose_train4.json raw/2971_dose_train4.json raw/2963_stock_train4.json raw/2971_stock_train4.json raw/3011_stock_train4.json --out summary_reproduced.json
python -m unittest -v test_native_window
```
Only safe aggregate scalar output is distributed; actual training
and score receipts remain local to the disposable replay.
