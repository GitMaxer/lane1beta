"""Recompute exact bag pairing, source-view decisions and negative controls."""
from pathlib import Path
import collections,json
base=Path(__file__).resolve().parent
def verify(path):
    d=json.loads(path.read_text())
    if not d["input_only"] or d["release_permitted"] or d["calibration"]["answer_used"] or d["calibration"]["heldout_used"] or d["calibration"]["B_filler_used_for_role_fit"]:
        raise ValueError("unqualified role/source test")
    rows=d["rows"];pairs=collections.defaultdict(list)
    for r in rows:
        if r["pair_id"] is not None:pairs[r["pair_id"]].append(r)
    if any(len(v)!=2 or v[0]["same_token_bag"]!=v[1]["same_token_bag"] or
      v[0]["same_token_bag"]!=(collections.Counter(v[0]["token_ids"])==collections.Counter(v[1]["token_ids"])) for v in pairs.values()):
        raise ValueError("unqualified paired bag")
    for view,inventory in d["source_roles"].items():
        heads={r["head"] for r in inventory}
        for r in rows:
            x=r["views"][view];status=x["observed"]
            if not set(x["heads"])<=heads:raise ValueError("foreign receipt")
            if status=="supported" and (len(x["heads"])!=1 or r["observed_position"] is None or r["local_status"]!="unique"):
                raise ValueError("unqualified supported role")
            if status=="conflicting" and len(x["heads"])<2:raise ValueError("missing conflicting head")
            if status=="unresolved_role" and r["observed_position"] is not None:raise ValueError("unresolved role got position")
            if status=="unobserved" and (x["heads"] or r["observed_position"] is None):raise ValueError("unobserved role mismatch")
        for cohort,z in d["summary"][view].items():
            if cohort=="exact_bag_pairs":
                matched=[v for v in pairs.values() if v[0]["same_token_bag"]]
                if z!=dict(total=len(matched),
                    both_status_correct=sum(all(r["views"][view]["expected"]==r["views"][view]["observed"] for r in v) for v in matched),
                    both_support_correct_bag=sum(all((r["views"][view]["expected"]=="supported")==r["views"][view]["any_token_supported"] for r in v) for v in matched)):
                    raise ValueError("paired aggregate mismatch")
            else:
                g=[r for r in rows if r["cohort"].split("-")[0]==cohort];x=[r["views"][view] for r in g]
                if z!=dict(total=len(g),status_correct=sum(r["expected"]==r["observed"] for r in x),
                    false_support=sum(r["expected"]!="supported" and r["observed"]=="supported" for r in x),
                    any_token_false_support=sum(r["expected"]!="supported" and r["any_token_supported"] for r in x),
                    wrong_role_support=sum(r["observed"]=="supported" and not r["exact_selected_role"] for r in x)):
                    raise ValueError("source-view aggregate mismatch")
    return d["summary"]
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
