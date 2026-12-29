"""Recompute same actual BPE-bag guarded polarity and negative controls."""
import collections,json
from pathlib import Path
base=Path(__file__).resolve().parent
def verify(p):
    d=json.loads(p.read_text());rows=d["rows"]
    if not d["input_only"] or d["release_permitted"] or d["answer_used"] or d["B_filler_used"] or d["heldout_used"]:raise ValueError("unqualified input audit")
    pairs=collections.defaultdict(list)
    for x in rows:
        if x["pair_id"] is not None:pairs[x["pair_id"]].append(x)
    if any(len(v)!=2 or v[0]["same_token_bag"]!=v[1]["same_token_bag"] or v[0]["same_token_bag"]!=(collections.Counter(v[0]["token_ids"])==collections.Counter(v[1]["token_ids"])) for v in pairs.values()):raise ValueError("actual bag mismatch")
    for c,z in d["summary"].items():
        if c=="exact_bag_pairs":
            g=[v for v in pairs.values() if v[0]["same_token_bag"]]
            expected=dict(total=len(g),baseline_both=sum(all(x["baseline_position"]==x["expected_position"] for x in v) for v in g),guarded_both=sum(all(x["position"]==x["expected_position"] for x in v) for v in g))
        else:
            g=[x for x in rows if x["cohort"]==c]
            expected=dict(total=len(g),baseline_correct=sum(x["baseline_position"]==x["expected_position"] for x in g),guarded_correct=sum(x["position"]==x["expected_position"] for x in g),statuses=dict(collections.Counter(x["receipt"]["status"] for x in g)))
        if expected!=z:raise ValueError("aggregate mismatch")
    return d["summary"]
if __name__=="__main__":print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
