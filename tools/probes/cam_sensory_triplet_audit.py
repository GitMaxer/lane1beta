"""Audit actual triplet evidence, exhaustive pair alternatives and output hashes."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_sensory_pair_audit import bank,verify_output
from tools.probes.cam_sensory_triplet_probe import calibration,summary,FIELDS

def audit_witness(w,ids,x,scales):
    q=np.asarray(w["inputs"],dtype=np.float64);e=w["energy"];errs=[]
    def chk(a,b):
        err=abs(float(a)-float(b));assert err<1e-8;errs.append(err)
    def single(r,dist):
        i=ids.index(r["eid"]);v=dist[i];others=np.delete(dist,i);runner=float(others.min());l=scales[i]
        chk(v,dist.min());chk(r["scale"],l)
        valid=l>1e-10 and v<runner and runner>0
        assert r["valid"]==valid
        if valid:chk(r["radius"],v/l);chk(r["ratio"],v/runner)
    for v,z in zip(w["views"],q,strict=True):
        assert data_sha256(torch.tensor(z,dtype=torch.float32))==v["input_sha256"]
        cos=x@z/(np.linalg.norm(x,axis=1)*np.linalg.norm(z))
        chk(cos[ids.index(v["cosine_top"])],cos.max())
    assert [v["tick"] for v in w["views"]]==list(range(w["views"][0]["tick"],w["views"][0]["tick"]+3))
    d=np.array([np.sum((x-z)**2,axis=1) for z in q])
    def joint(r,idx):
        n=len(idx);v=q[list(idx)];ds=d[list(idx)];m=v.mean(axis=0)
        md=np.sum((x-m)**2,axis=1);ssw=float(np.sum((v-m)**2))
        i=ids.index(r["eid"]);res=md[i];l=scales[i];runner=float(np.delete(md,i).min())
        chk(res,md.min());chk(r["scale"],l)
        same=float(ds[:,i].sum());chk(same,n*res+ssw)
        # Any nonidentical assignment includes at least one unequal pair.
        # Minimize that pair through an exhaustive N×N matrix and the
        # remaining view freely. Independent of runtime top-two logic.
        alt=[]
        for a in range(n):
            for b in range(a+1,n):
                z=ds[a][:,None]+ds[b][None,:];np.fill_diagonal(z,np.inf)
                alt.append(float(z.min())+sum(float(ds[c].min()) for c in range(n) if c not in (a,b)))
        distinct=min(alt)
        di=[ids.index(z) for z in r["distinct_ids"]];assert len(di)==n and len(set(di))>1
        chk(r["distinct_energy"],distinct);chk(r["distinct_energy"],sum(ds[c,j] for c,j in enumerate(di)))
        chk(r["same_energy"],same);chk(r["midpoint_residual" if n==2 else "centroid_residual"],res)
        noise=ssw/2 if n==2 else ssw
        chk(r["half_difference_energy" if n==2 else "within_energy"],noise)
        valid=l>1e-10 and res<runner and runner>0;assert r["valid"]==valid
        if valid:
            chk(r["radius"],res/l);chk(r["ratio"],res/runner);chk(r["conflict"],(distinct-same)/l);chk(r["view_cap"],ds[:,i].max()/l)
        eps=1e-12*max(1.,l);nv=valid and (noise>eps or res<=eps);assert r["noise_valid"]==nv
        if nv:chk(r["noise_ratio"],(res/noise if n==2 else 6*res/noise) if noise>eps else 0.)
        else:assert r["noise_ratio"] is None
        return i,l
    for j,r in enumerate(e["all_three"]["singles"]):single(r,d[j])
    joint(e["all_three"]["joint"],(0,1,2))
    for p,(i,j,k) in zip(e["pairs"],((0,1,2),(0,2,1),(1,2,0)),strict=True):
        assert p["indices"]==[i,j] and p["remaining"]==k and p["third"]==e["all_three"]["singles"][k]
        r=p["energy"]["joint"];idx,l=joint(r,(i,j))
        valid=r["valid"] and p["third"]["valid"];assert p["valid"]==valid
        if valid:chk(p["third_candidate_radius"],d[k,idx]/l);chk(p["third_excess"],(d[k,idx]-d[k].min())/l)
    return max(errs)

def decision(w,p):
    e=w["energy"];k=p["triplet_kind"]
    def joint(r):
        return r["valid"] and r["noise_valid"] and r["radius"]<=p["energy_radius"] and r["ratio"]<=p["energy_ratio"] and r["conflict"]>=p["energy_conflict"] and r["view_cap"]<=p["energy_view_cap"] and r["noise_ratio"]<=p["energy_noise_limit"]
    if k=="single_third":
        r=e["all_three"]["singles"][2];return r["eid"] if r["valid"] and r["radius"]<=p["energy_radius"] and r["ratio"]<=p["energy_ratio"] else None
    if k in ("pair_first_two","all_three"):
        r=e["pairs"][0]["energy"]["joint"] if k=="pair_first_two" else e["all_three"]["joint"]
        return r["eid"] if joint(r) else None
    hits=[]
    for a in e["pairs"]:
        r=a["energy"]["joint"];third=a["third"]
        if a["valid"] and joint(r) and a["third_candidate_radius"]<=p["energy_view_cap"] and a["third_excess"]<=p["triplet_excess"]:
            if not (third["eid"]!=r["eid"] and third["radius"]<=p["triplet_alt_radius"] and third["ratio"]<=p["triplet_alt_ratio"]):hits.append(r["eid"])
    return hits[0] if hits and len(set(hits))==1 else None

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_TRIPLET" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    assert {f["seed"] for f in raw["development"]}==set(raw["development_seeds"]) and {f["seed"] for f in raw["held"]}==set(raw["reserve_seeds"])
    groups=calibration(raw["development"]);assert groups==raw["calibration"]
    for k,g in groups.items():assert all(raw["policies"][k][f]==g["best"][f] for f in FIELDS)
    err=0.;ticks=[0,0]
    for ix,key in enumerate(("development","held")):
        for f in raw[key]:
            ids,_,writer=bank(f);x=np.array([r["input"] for r in f["bank"]],dtype=np.float64)
            dist=np.sum((x[:,None,:]-x[None,:,:])**2,axis=-1);np.fill_diagonal(dist,np.inf);scale=dist.min(axis=1)
            primary={}
            for p in f["panels"]:
                n=f["load"]+f["load"]//4;count=n+f["load"]//4 if p["condition"]=="independent" else n
                assert len(p["labels"])==len(p["witnesses"])==len(p["source_indices"])==count
                assert sorted(s[3] for s in p["source_indices"])==list(range(count))
                for label,w,si in zip(p["labels"],p["witnesses"],p["source_indices"],strict=True):
                    a,b,c,i=si;assert all(0<=j<n for j in (a,b,c))
                    assert label==("conflict" if len({a,b,c})>1 else ids[a] if a<f["load"] else None)
                    if i<n:assert a==b==c==i
                    else:assert len({a,b,c})>1
                    if p["condition"]=="independent":primary[(p["noise"],i)]=w["inputs"][0]
                    else:
                        assert w["inputs"][0]==primary[(p["noise"],i)]
                        if p["condition"]=="repeat":assert w["inputs"][0]==w["inputs"][1]==w["inputs"][2]
                    err=max(err,audit_witness(w,ids,x,scale))
                for mode,a in p["arms"].items():
                    assert a["physical_ticks"]==3*count and len(a["rows"])==count;ticks[ix]+=a["physical_ticks"]
                    for w,r in zip(p["witnesses"],a["rows"],strict=True):
                        eid=decision(w,raw["policies"][mode]) if ix else None
                        for z,v,expected in zip(r,w["views"],(None,None,eid),strict=True):verify_output(z,None,v,writer,expected)
    s,recovery=summary(raw["held"]);assert s==raw["summary"] and recovery==raw["recovery"]
    return dict(calibration={k:dict(best=v["best"],trials=len(v["trials"]),feasible=v["feasible"]) for k,v in groups.items()},summary=s,recovery=recovery,
        training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),dev_read_ticks=ticks[0],held_read_ticks=ticks[1],max_independent_energy_error=err)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_TRIPLET_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ("summary","recovery")},flush=True)
if __name__=="__main__":main()
