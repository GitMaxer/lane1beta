# Reproduce P55
Pure Python stdlib archive audit; existing native mechanics fixture additionally requires PyTorch and Purple's runtime requirements. Run from this directory inside a repo containing the exact V17f donor commit.
```bash
ref=50f7642b8ca8b684d7ec0fff5fd993620686b342
base=experiments/knowledge_core_unification/blue_hmce_engineering/results_v17f_replay
tmp=$(mktemp -d)
for i in 00 01 02; do
  git show "$ref:$base/3719-A192-B96-replay.jsonl.gz.part-$i" > "$tmp/part-$i" || exit 1
done
(cd "$tmp" && sha256sum -c <<'CHECK'
d5df977d661d59df7f00ee2e5292aaaed5d000646714a0b335d427e8867efdae  part-00
b655a28e5dba0a2a2b96132528e75572e61ce2b17aa187f3206132bbf72ba8ad  part-01
a20687b1537f94fbc06ce29cd729b7445ed53475aad6c655c17cf5d395ece0e2  part-02
CHECK
) || exit 1
cat "$tmp"/part-0{0,1,2} > "$tmp/raw.jsonl.gz"
python -m unittest -v test_audit
python audit.py "$tmp/raw.jsonl.gz" --out "$tmp/result.json"
cmp "$tmp/result.json" results.json
export PYTHONPATH="$(git rev-parse --show-toplevel):${PYTHONPATH:-}"
python -m unittest -v native_mechanics
sha256sum -c SHA256SUMS
```
The exact native mechanical fixture's `flat.py` SHA256 was 65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30 at Purple pin 69a2b1a90c83e98840a9f255ed43c7bb7a7ae146. Mechanical test uses real method but fixture delivery, not fresh physiology or live authority. Reproduce the target/exact mutation check (only expected/exact changed):
```python
import gzip,json
from audit import TAGS,inspect
with gzip.open(path,'rb') as f:
    for l in f:
        x=json.loads(l)
        if x['stage']=='v17_actual_free' and x['tag'] in TAGS:
            assert inspect(x)==inspect(dict(x,expected=[999],exact=not x['exact']))
```
