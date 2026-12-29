"""Audit all physical paired energy witnesses independently of the runtime."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_sensory_pair_audit import bank,verify_witness,verify_output,choose,calibration
from tools.probes.cam_sensory_pair_energy_probe import energy_calibrate,summary

def verify_energy(w,ids,x,scales):
    e=w["pair"]["energy"];a=np.asarray(w["first_input"],dtype=np.float64);b=np.asarray(w["second_input"],dtype=np.float64)
    mid=(a+b)*.5;delta=float(np.sum(((a-b)*.5)**2));d=[np.einsum("ij,ij->i",x-q,x-q) for q in (a,b,mid)]
    ranks=[e["first_ranks"],e["second_ranks"],e["midpoint_ranks"]];err=0.
    for r,vals in zip(ranks,d,strict=True):
        assert r==sorted(r,key=lambda q:(q[1],q[0])) and {q[0] for q in r}==set(ids)
        err=max(err,max(abs(v-vals[ids.index(eid)]) for eid,v in r))
    for k,r in zip(("first","second"),ranks[:2],strict=True):
        f=e[k];eid,v=r[0];scale=scales[ids.index(eid)];runner=r[1][1]
        assert f["eid"]==eid and f["valid"]==(scale>1e-10 and v<runner and runner>0)
        err=max(err,abs(f["scale"]-scale))
        if f["valid"]:err=max(err,abs(f["radius"]-v/scale),abs(f["ratio"]-v/runner))
    f=e["joint"];r=ranks[2];eid,v=r[0];scale=scales[ids.index(eid)];runner=r[1][1]
    d1=dict(ranks[0]);d2=dict(ranks[1]);same=d1[eid]+d2[eid]
    alt=np.array([d1[i] for i in ids])[:,None]+np.array([d2[i] for i in ids])[None,:]
    np.fill_diagonal(alt,np.inf);minimum=float(alt.min())
    i,j=f["distinct_ids"];assert i!=j and i in d1 and j in d2
    err=max(err,abs(f["distinct_energy"]-minimum),abs(f["distinct_energy"]-(d1[i]+d2[j])),
            abs(f["same_energy"]-same),abs(same-2*(v+delta)),abs(f["midpoint_residual"]-v),
            abs(f["half_difference_energy"]-delta),abs(f["scale"]-scale))
    valid=scale>1e-10 and v<runner and runner>0;assert f["eid"]==eid and f["valid"]==valid
    if valid:err=max(err,abs(f["radius"]-v/scale),abs(f["ratio"]-v/runner),abs(f["conflict"]-(minimum-same)/scale),abs(f["view_cap"]-max(d1[eid],d2[eid])/scale))
    eps=1e-12*max(1.,scale);nv=valid and (delta>eps or v<=eps);assert f["noise_valid"]==nv
    if nv:err=max(err,abs(f["noise_ratio"]-(v/delta if delta>eps else 0.)))
    else:assert f["noise_ratio"] is None
    assert err<1e-8
    return err

def decision(p,policy):
    k=policy["energy_kind"]
    if k=="cosine":return choose(p,policy)
    r=p["energy"]["second"] if k=="single_second" else p["energy"]["joint"]
    take=r["valid"] and r["radius"]<=policy["energy_radius"] and r["ratio"]<=policy["energy_ratio"]
    if k!="single_second":take=take and r["conflict"]>=policy["energy_conflict"] and r["view_cap"]<=policy["energy_view_cap"]
    if k=="joint_noise":take=take and r["noise_valid"] and r["noise_ratio"]<=policy["energy_noise_limit"]
    return r["eid"] if take else None

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_PAIR_ENERGY" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    c=calibration(raw);eng=energy_calibrate(raw["development"])
    assert eng==raw["energy_calibration"]
    for k,g in eng.items():
        assert all(raw["policies"][k][f]==v for f,v in g["best"].items() if f.startswith("energy_"))
    errs=[0.]*4;energy_error=0.;ticks=[0,0]
    for ix,key in enumerate(("development","held")):
        for f in raw[key]:
            ids,unit,writer=bank(f);x=np.array([r["input"] for r in f["bank"]],dtype=np.float64)
            dist=np.sum((x[:,None,:]-x[None,:,:])**2,axis=-1);np.fill_diagonal(dist,np.inf);scale=dist.min(axis=1)
            primary={}
            for p in f["panels"]:
                n=f["load"]+f["load"]//4;count=n+f["load"]//4 if p["condition"] in ("independent","gain_shift") else n
                assert len(p["labels"])==len(p["witnesses"])==len(p["source_indices"])==count
                assert sorted(q[2] for q in p["source_indices"])==list(range(count))
                for j,(label,w,indices) in enumerate(zip(p["labels"],p["witnesses"],p["source_indices"],strict=True)):
                    a,b,i=indices;assert 0<=a<n and 0<=b<n
                    assert label==("conflict" if a!=b else ids[a] if a<f["load"] else None)
                    if i<n:assert a==b==i
                    else:assert a!=b
                    if p["condition"]=="independent":primary[(p["noise"],i)]=w
                    elif p["condition"]=="gain_shift":
                        base=primary[(p["noise"],i)];g1,g2=p["gains"][j]
                        assert .59<g1<1.41 and .59<g2<1.41
                        assert (np.array(base["first_input"],dtype=np.float32)*np.float32(g1)).tolist()==w["first_input"]
                        assert (np.array(base["second_input"],dtype=np.float32)*np.float32(g2)).tolist()==w["second_input"]
                    else:
                        assert w["first_input"]==primary[(p["noise"],i)]["first_input"]
                        if p["condition"]=="repeat":assert w["first_input"]==w["second_input"]
                    errs=[max(a,b) for a,b in zip(errs,verify_witness(w,ids,unit),strict=True)]
                    energy_error=max(energy_error,verify_energy(w,ids,x,scale))
                for mode,a in p["arms"].items():
                    assert a["physical_ticks"]==2*count and len(a["rows"])==count;ticks[ix]+=a["physical_ticks"]
                    for w,r in zip(p["witnesses"],a["rows"],strict=True):
                        pair=w["pair"];eid=decision(pair,raw["policies"][mode]) if ix else None
                        verify_output(r[0],pair,pair["first"],writer,None);verify_output(r[1],pair,pair["second"],writer,eid)
    s,recovery=summary(raw["held"]);assert s==raw["summary"] and recovery==raw["recovery"]
    return dict(cosine_calibration=c,energy_calibration={k:dict(best=v["best"],trials=len(v["trials"])) for k,v in eng.items()},summary=s,recovery=recovery,
        max_independent_score_error=errs[0],max_independent_geometry_error=errs[1],max_independent_radial_error=errs[2],max_independent_agreement_error=errs[3],max_independent_energy_error=energy_error,
        training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),dev_read_ticks=ticks[0],held_read_ticks=ticks[1])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_PAIR_ENERGY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ("summary","recovery")},flush=True)
if __name__=="__main__":main()
