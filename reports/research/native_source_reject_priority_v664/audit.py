"""Pre-state-only priorities on actual historical V657 gap/capture receipts."""
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import numpy as np

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]))
from tools.probes.deep_research.native_source_reject_priority import source_priority,witness_cost
v657=base.parent/"native_source_state_admission_v657"
spec=importlib.util.spec_from_file_location("verify_v657",v657/"verify_results.py")
verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)

def analyze(path):
    qualified=verifier.verify(path)
    d=json.loads(path.read_text())
    r=d["coupled_arms"]["slab_1"]
    out={}
    rng=random.Random(6641)
    pre=r["post_AB_current_trace"]
    for name,m in r["state_admission_candidates"].items():
        order=tuple(v["key"] for v in pre["receipts"])
        if order!=tuple(v["key"] for v in m["post_trace"]["receipts"]):raise ValueError("prior/post source order mismatch")
        prior_keys=tuple(map(tuple,m["pre_keys"]))
        # Candidate order uses only PRE candidate margin rows; no post score, post tick, or lost label.
        choices={"original":order,**{p:source_priority(order,prior_keys,m["pre_content"],m["pre_role"],eos=50256,policy=p) for p in ("weakest","coverage")}}
        ticks={v["key"]:v["physical_ticks"] for v in m["post_trace"]["receipts"]}
        lost={v["key"][0] for v in m["gate"]["rows"] if v["protected"] and not v["retained"]}
        res={k:witness_cost(v,ticks,lost,protected_count=m["gate"]["protected"]) for k,v in choices.items()}
        if not all(v["admitted"]==m["gate"]["admitted"] for v in res.values()):
            raise ValueError("detached ordering decision mismatch")
        shuffled=[witness_cost(rng.sample(order,len(order)),ticks,lost,protected_count=m["gate"]["protected"])["capture_ticks"] for _ in range(4096)]
        if m["gate"]["admitted"]:pre=m["post_trace"]
        out[name]=dict(full_ticks=sum(ticks.values()),lost_prompts=len(lost),priority_orders=choices,policies=res,
                       random_reference=dict(samples=len(shuffled),mean=statistics.mean(shuffled),
                           q05_q50_q95=[float(v) for v in np.quantile(shuffled,[.05,.5,.95])]))
    return dict(seed=d["seed"],historical_full_status=qualified["status"],post_score_used_for_priority=False,native_reordering_executed=False,
                candidates=out,full_ticks=sum(v["full_ticks"] for v in out.values()),
                hypothetical_totals={p:sum(v["policies"][p]["capture_ticks"] for v in out.values()) for p in ("original","weakest","coverage")})
if __name__=="__main__":
 print(json.dumps({p.stem:analyze(p) for p in sorted(v657.glob("seed-*.json"))},indent=2))
