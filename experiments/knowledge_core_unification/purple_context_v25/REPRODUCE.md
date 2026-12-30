Use P19 exact common dependencies/source and public BPE assets.
```sh
for seed in 2963 2971; do
 for kindroute in signed:context orthogonal:context signed:sham; do
  kind=${kindroute%:*}; route=${kindroute#*:}
  python run.py --seed "$seed" --kind "$kind" --route "$route" --angle .125 --repo "$REPO" --assets "$ASSETS" --out "raw/${seed}_${kind}_${route}.json"
 done
done
python audit.py raw/*.json --baseline-dir ../purple_context_v19/raw --out summary_reproduced.json
python -m unittest -v test_frame
```
Actual candidate/native input tensor receipts remain local.
