"""Recompute actual variable span and ordered source membership evidence."""
import collections,json
from pathlib import Path
base=Path(__file__).resolve().parent
def verify(p):
    d=json.loads(p.read_text());rows=d["rows"]
    if not d["input_only"] or d["release_permitted"] or any(d["calibration"][k] for k in ("answer_used","B_filler_used","heldout_used")):raise ValueError("unqualified span source audit")
    pairs=collections.defaultdict(list)
    for r in rows:
        if r["pair_id"] is not None:pairs[r["pair_id"]].append(r)
    if any(len(v)!=2 for v in pairs.values()):raise ValueError("unpaired bag contrast")
    for k,view in d["views"].items():
        heads={x["head"] for x in view}
        for r in rows:
            x=r["views"][k]
            if not set(x["heads"])<=heads:raise ValueError("foreign source")
            if x["observed"]=="supported" and (r["span"] is None or len(x["heads"])!=1):raise ValueError("unqualified source support")
            if x["observed"]=="conflicting" and len(x["heads"])<2:raise ValueError("missing conflicting head")
        for c,z in d["summary"][k].items():
            if c=="exact_bag_pairs":
                g=[v for v in pairs.values() if collections.Counter(v[0]["token_ids"])==collections.Counter(v[1]["token_ids"])]
                expected=dict(total=len(g),both_source_correct=sum(all(r["views"][k]["expected"]==r["views"][k]["observed"] for r in v) for v in g),bag_both_correct=sum(all((r["views"][k]["expected"]=="supported")==r["views"][k]["bag_supported"] for r in v) for v in g))
            else:
                g=[r for r in rows if r["cohort"]==c]
                expected=dict(total=len(g),span_correct=sum(r["span"]==r["expected_span"] for r in g),source_correct=sum(r["views"][k]["expected"]==r["views"][k]["observed"] for r in g),false_support=sum(r["views"][k]["expected"]!="supported" and r["views"][k]["observed"]=="supported" for r in g),bag_false_support=sum(r["views"][k]["expected"]!="supported" and r["views"][k]["bag_supported"] for r in g))
            if expected!=z:raise ValueError("aggregate mismatch")
    return d["summary"]
if __name__=="__main__":print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
