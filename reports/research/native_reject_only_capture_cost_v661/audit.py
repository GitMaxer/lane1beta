"""Counterfactual exact reject-only witness at unchanged prompt boundaries."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
src=base.parent/"native_source_state_admission_v657"
def audit(path):
    d=json.loads(path.read_text());r=d["coupled_arms"]["slab_1"]
    out={}
    for name,m in r["state_admission_candidates"].items():
        gate=m["gate"];trace=m["post_trace"];rc=trace["receipts"]
        before=sum(x["physical_ticks"] for x in rc)
        if before!=trace["capture_ticks"]:raise ValueError("actual capture tick mismatch")
        lost=[x for x in gate["rows"] if x["protected"] and not x["retained"]]
        if len(lost)!=gate["lost"] or bool(gate["protected"]>0 and not lost)!=gate["admitted"]:
            raise ValueError("unqualified gate receipt")
        lost_keys={x["key"][0] for x in lost};witness=None;used=0;seen=0
        for i,x in enumerate(rc):
            used+=x["physical_ticks"];seen+=1
            if x["key"] in lost_keys:
                witness=dict(prompt_index=i,key=x["key"],lost_positions=[z["key"] for z in lost if z["key"][0]==x["key"]]);break
        if gate["admitted"] or not lost:
            if witness is not None:raise ValueError("admitted gate has reject witness")
            used=before;seen=len(rc)
        elif witness is None:raise ValueError("lost position lacks actual source-prompt receipt")
        remaining=rc[seen:]
        out[name]=dict(actual_capture_ticks=before,unchanged_order_counterfactual_ticks=used,
                       conditional_ticks_avoided=before-used,actual_prompts=len(rc),counterfactual_measured_prompts=seen,
                       censored_prompts=len(remaining),censored_physical_positions=sum(len(x["positions"]) for x in remaining),
                       admitted=gate["admitted"],witness=witness)
    return dict(seed=d["seed"],offline_counterfactual=True,actual_runtime_speedup_measured=False,
                policy="reject on first actual lost formerly positive row; accept only after all prompts",
                candidates=out,actual_candidate_capture_ticks=sum(x["actual_capture_ticks"] for x in out.values()),
                counterfactual_candidate_capture_ticks=sum(x["unchanged_order_counterfactual_ticks"] for x in out.values()))
if __name__=="__main__":
 print(json.dumps({p.stem:audit(p) for p in sorted(src.glob("seed-*.json"))},indent=2))
