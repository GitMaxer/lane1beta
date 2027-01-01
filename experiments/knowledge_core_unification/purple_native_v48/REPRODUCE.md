# Reproduction
Requires Python 3 and NumPy. All inputs are existing public Git blobs from exact donor pin; do not replace them with synthesized arrays. Run from this experiment's directory with a local repository containing the donor commit (fetch exact pin if needed).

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
```

Whole uncompressed SHA, terminal restore, count/cohort, exact native EOS, actual rank/prefix/decision ledger, eventless no_mesh_event and free target checks are also enforced at runtime. SHA256 audit allows deterministic comparisons of tensor receipts without replaying physical states.
