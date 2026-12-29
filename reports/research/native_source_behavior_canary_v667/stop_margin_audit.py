"""Descriptive paired first physical EOS margin shifts; no threshold or fit."""
import json
import statistics
from pathlib import Path
base=Path(__file__).resolve().parent

def audit(path):
    d=json.loads(path.read_text())
    if d["status"]!="complete" or not d["fitted_owner_restored"] or not d["behavior_canary"]:
        raise ValueError("unqualified behavior canary")
    out={}
    for group,pre in d["behavior"]["pre"]["reports"].items():
        post=d["behavior"]["candidate"]["reports"][group]
        pairs=[]
        for a,b in zip(pre["rows"],post["rows"],strict=True):
            if a["case_id"]!=b["case_id"] or not a["native_surface_verified"] or not b["native_surface_verified"]:
                raise ValueError("paired physical raw inventory mismatch")
            x=a["raw_decisions"][0];y=b["raw_decisions"][0]
            if not x["eventful"] or not y["eventful"] or x["vocabulary"]!=50257 or y["vocabulary"]!=50257:
                raise ValueError("first physical event missing")
            u=x["raw_eos"];v=y["raw_eos"]
            if u["winner_token_id"]!=x["argmax"] or v["winner_token_id"]!=y["argmax"]:
                raise ValueError("first physical argmax mismatch")
            pairs.append(dict(case_id=a["case_id"],pre_margin=u["eos_margin"],post_margin=v["eos_margin"],
                              delta=v["eos_margin"]-u["eos_margin"],pre_rank=u["eos_rank"],post_rank=v["eos_rank"],
                              pre_selected=x["selected"],post_selected=y["selected"],pre_correct=a["completed_correct"],
                              post_correct=b["completed_correct"]))
        pre_margin=[p["pre_margin"] for p in pairs];post_margin=[p["post_margin"] for p in pairs];delta=[p["delta"] for p in pairs]
        values=lambda v:dict(min=min(v),median=statistics.median(v),max=max(v))
        out[group]=dict(cases=len(pairs),pre_margin=values(pre_margin),post_margin=values(post_margin),paired_delta=values(delta),
                        increases=sum(x>0 for x in delta),first_eos_pre=sum(p["pre_selected"]==50256 for p in pairs),
                        first_eos_post=sum(p["post_selected"]==50256 for p in pairs),pairs=pairs)
    return dict(seed=d["seed"],descriptive_only=True,threshold_fitted=False,causal_attribution=False,groups=out)

if __name__=="__main__":
 print(json.dumps({p.stem:audit(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
