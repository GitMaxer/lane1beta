"""Audit locked-policy hard pairs with exactly identical majority observations."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_sensory_pair_audit import bank,verify_output
from tools.probes.cam_sensory_triplet_audit import audit_witness,decision

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_TRIPLET_HARD"
    totals={};max_error=0.;ticks=0
    for f in raw["fixtures"]:
        ids,_,writer=bank(f)
        x=np.array([r["input"] for r in f["bank"]],dtype=np.float64)
        dist=np.sum((x[:,None,:]-x[None,:,:])**2,axis=-1);np.fill_diagonal(dist,np.inf);scale=dist.min(axis=1)
        for p in f["panels"]:
            assert len(p["witnesses"])==len(p["labels"])==len(p["cases"])==2*f["load"]
            for i in range(f["load"]):
                a,b=p["cases"][2*i:2*i+2];u,v=p["witnesses"][2*i:2*i+2]
                assert a["variant"]=="weak_same" and b["variant"]=="strong_conflict"
                assert a["source"]==b["source"]==i and a["minority_position"]==b["minority_position"]==i%3
                assert a["alternate"]==b["alternate"]!=i
                assert abs(dist[i,a["alternate"]]-scale[i])<1e-8
                assert p["labels"][2*i]==ids[i] and p["labels"][2*i+1]=="conflict"
                majority=[k for k in range(3) if k!=i%3]
                assert all(u["inputs"][k]==v["inputs"][k] for k in majority)
                assert u["inputs"][i%3]!=v["inputs"][i%3]
                if p["regime"]=="repeat":assert u["inputs"][majority[0]]==u["inputs"][majority[1]]
                max_error=max(max_error,audit_witness(u,ids,x,scale),audit_witness(v,ids,x,scale))
            for k,arm in p["arms"].items():
                assert len(arm["rows"])==2*f["load"] and arm["physical_ticks"]==6*f["load"];ticks+=arm["physical_ticks"]
                policy=dict(raw["policies"][k],triplet_kind=k)
                r=totals.setdefault((k,p["regime"]),dict(known=0,conflict=0,correct=0,wrong=0,conflict_admitted=0,paired_success=0))
                for i,(label,w,z) in enumerate(zip(p["labels"],p["witnesses"],arm["rows"],strict=True)):
                    eid=decision(w,policy)
                    for out,v,expected in zip(z,w["views"],(None,None,eid),strict=True):verify_output(out,None,v,writer,expected)
                    if label=="conflict":r["conflict"]+=1;r["conflict_admitted"]+=int(eid is not None)
                    else:r["known"]+=1;r["correct"]+=int(eid==label);r["wrong"]+=int(eid is not None and eid!=label)
                    if i%2==1:r["paired_success"]+=int(arm["rows"][i-1][-1]["chosen_eid"]==p["labels"][i-1] and eid is None)
    return dict(training_writes=sum(f["load"] for f in raw["fixtures"]),physical_ticks=ticks,max_independent_energy_error=max_error,
        summary=[dict(mode=k[0],regime=k[1],**v) for k,v in sorted(totals.items())])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_TRIPLET_HARD_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print(result,flush=True)
if __name__=="__main__":main()
