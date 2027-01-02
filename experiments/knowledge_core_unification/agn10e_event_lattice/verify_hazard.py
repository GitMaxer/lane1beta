"""Reaggregate protected remote harm without role/response filtering."""
from collections import Counter
import argparse,hashlib,json,math
from pathlib import Path
from verify import audit_panel,receipts,finite_tree,TRAIN,CHECK

def harm_aggregate(observations):
    c=Counter(observed_events=0,live_receiver_events=0,protected_cells=0,protected_eroded_cells=0,
              protected_spike_changes=0,protected_sign_changes=0,positive_harm_sum=0.)
    peak=0.;hazard_edges=set()
    for x in observations:
        assert x["source"]!=x["destination"] and 1<=x["lag"]<=3 and x["pulse_step"]+x["lag"]<6
        assert x["dose"]>0 and abs(x["dose"]-.10)<=3e-6
        assert all(len(x[k])==64 for k in ("protected","base_margin","other_margin","base_sd","base_spike","other_spike"))
        c["observed_events"]+=1;c["live_receiver_events"]+=int(x["receiver_live"])
        for mask,a,b,sd,s,t in zip(x["protected"],x["base_margin"],x["other_margin"],x["base_sd"],x["base_spike"],x["other_spike"],strict=True):
            assert mask in (0,1) and s in (0,1) and t in (0,1) and sd>=0
            if not mask:continue
            c["protected_cells"]+=1
            sign=1 if a>0 else -1 if a<0 else 0
            d=sign*(a-b)
            c["protected_spike_changes"]+=int(s!=t)
            c["protected_sign_changes"]+=int((a>0)!=(b>0))
            if d>2e-6:
                c["protected_eroded_cells"]+=1
                rate=d/math.sqrt(sd**2+.025**2)/x["dose"]
                c["positive_harm_sum"]+=rate;peak=max(peak,rate);hazard_edges.add((x["source"],x["destination"]))
    return dict(c,peak_harm_per_l2=peak,hazard_edges=len(hazard_edges))

def verify_hazard(r,prior):
    finite_tree(r);assert r["version"]=="AGN10E-source-harm-pilot-v1" and r["seed"]==prior["seed"]==19603
    assert r["complete"] is True and r["rollback"] and r["native_weight_writes"]==r["admitted_updates"]==0
    p=r["panels"];assert len(p)==6 and r["actual_ticks"]==sum(x["ticks"] for x in p)==987
    audit_panel(p[0],.025,("base",),(1,2,7,22,55,89),2)
    probes=("base","probe0","probe1","probe2","probe3")
    for x,ph in zip(p[1:5],TRAIN+CHECK):audit_panel(x,.10,probes,(ph,),1)
    audit_panel(p[5],.025,("base","pullback"),TRAIN,1)
    # Exact same isolated intervention and scalar physical control receipts.
    pulses=[]
    for i,now in enumerate(p):
        old=prior["panels"][i]
        assert old["stage"]==now["stage"]
        for a,b in zip(old["sessions"],now["sessions"],strict=True):
            assert (a["phase"],a["group"])==(b["phase"],b["group"])
            for arm in b["costs"]:
                for x,y in zip(a["costs"][arm],b["costs"][arm],strict=True):
                    assert receipts(x)==receipts(y)
                    if arm.startswith("probe"):
                        pulses.extend((a["phase"],t["zone"],t["step"],t["dose"]) for t in y["actions"] if t["dose"]>0)
        for a,b in zip(old["rows"],now["rows"],strict=True):
            for arm in b["metrics"]:
                assert a["metrics"][arm]["mean_score"]==b["metrics"][arm]["mean_score"]
                assert a["role_guard"][arm]==b["role_guard"][arm] and a["context_retention"][arm]==b["context_retention"][arm]
    assert len(pulses)==r["old_useful_graph"]["isolated_pulses"] and r["old_useful_graph"]==prior["graph"]
    assert r["remote_opportunities"]>=len(r["observations"])
    for x in r["observations"]:
        assert (x["phase"],x["source"],x["pulse_step"],x["dose"]) in pulses
    harm=harm_aggregate(r["observations"])
    d=r["local_debit_audit"];assert 0<=d.get("vetoes",0)<=d.get("attempts",0)
    assert all(0<=v<=d.get("vetoes",0) for k,v in d.items() if k not in ("attempts","vetoes"))
    return dict(valid=True,seed=r["seed"],actual_ticks=r["actual_ticks"],scope=r["scope"],rollback=True,
        native_weight_writes=0,admitted_updates=0,elapsed_seconds=r["elapsed_seconds"],
        same_physical_receipts_and_score=True,isolated_pulses=len(pulses),remote_opportunities=r["remote_opportunities"],
        harm=harm,local_debit_audit=d)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("prior",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();raw=a.receipt.read_bytes();s=verify_hazard(json.loads(raw),json.loads(a.prior.read_bytes()))
    s["receipt_sha256"]=hashlib.sha256(raw).hexdigest();a.out.write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print(json.dumps(s,allow_nan=False))
