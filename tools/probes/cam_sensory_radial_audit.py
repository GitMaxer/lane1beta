"""Independent native radial score, exact output, and locked calibration audit."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from tools.probes.cam_sensory_geometry_audit import witness,check_row

THRESHOLDS=(.5,.6,.7,.75,.8,.85,.9,.95,1.)
MARGINS=(0.,.005,.01,.025,.05,.1,.15,.2,.3)
GEOMETRY={"relative":(.1,.2,.3,.4,.5,.65,.8,1.),"bisector":(.03,.05,.08,.1,.15,.2,.3,.4)}
RADII=(.1,.2,.25,.35,.5,.65,.8,1.,1.25,1.5)
RADIAL=("nearest","third","query_second")

def verify_radial(r,ids,unit,q_values,policy=None):
    if "radial" not in r:return 0.,policy
    _,rank=next(iter(r["ranks"].items()));m=r["radial"]
    q=np.array(q_values,dtype=np.float64);q=q/np.linalg.norm(q)
    i,j=(ids.index(rank[x][0]) for x in (0,1))
    d=np.sum((unit-unit[i])**2,axis=1)*.5
    ds=np.sort(np.delete(d,i))
    q1=float(np.sum((q-unit[i])**2)*.5);q2=float(np.sum((q-unit[j])**2)*.5)
    valid=r["geometry"]["valid"] and len(rank)>=4 and ds[0]>1e-8 and q2>1e-8
    assert m["valid"]==valid
    if not valid:
        assert all(m[k] is None for k in RADIAL)
        return 0.,dict(policy,mode="geometry_admit",threshold=2.) if policy is not None else None
    ref=dict(nearest=q1/ds[0],third=q1/ds[2],query_second=q1/q2,
             nearest_scale=ds[0],third_scale=ds[2],query_second_scale=q2)
    err=max(abs(m[k]-v) for k,v in ref.items());assert err<2e-6
    if policy is not None:
        assert policy["mode"]=="radial_admit"
        take=m[policy["radial_kind"]]<=policy["radial_limit"]
        policy=dict(policy,mode="geometry_admit")
        if not take:policy["threshold"]=2.
    return err,policy

def calibration(raw):
    obs=[(label,r) for f in raw["development"] for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    y=np.array([-1 if label is None else label for label,_ in obs]);ranks=[r["ranks"]["radial_observe"] for _,r in obs]
    eid=np.array([r[0][0] for r in ranks]);s=np.array([r[0][1] for r in ranks]);g=np.array([r[0][1]-r[1][1] for r in ranks])
    gg={k:np.array([r["geometry"][k] if r["geometry"]["valid"] else -1. for _,r in obs]) for k in GEOMETRY}
    rr={k:np.array([r["radial"][k] if r["radial"]["valid"] else np.inf for _,r in obs]) for k in RADIAL}
    good=y==eid;bad=(y>=0)&~good;unk=y<0;total=int((y>=0).sum());nunknown=int(unk.sum())
    selected={}
    for mode,group in raw["calibration"].items():
        if mode=="raw": combos=[(None,0.,None,0.)]
        elif mode in GEOMETRY:combos=[(mode,g,None,0.) for g in GEOMETRY[mode]]
        elif mode=="radial":combos=[("relative",0.,r,t) for r in RADIAL for t in RADII]
        elif mode=="joint":combos=[(k,g,r,t) for k in GEOMETRY for g in GEOMETRY[k] for r in RADIAL for t in RADII]
        else:raise AssertionError("Unexpected candidate family")
        expected={(th,m,*c) for th in THRESHOLDS for m in MARGINS if mode=="raw" or m>=.005 for c in combos}
        records=group["trials"];observed={(r["threshold"],r["margin"],r["geometry_kind"],r["geometry_threshold"],r["radial_kind"],r["radial_limit"]) for r in records}
        assert observed==expected and len(records)==len(expected)
        for t in records:
            assert t["kind"]==mode
            a=(s>=t["threshold"])&(g>0)&(g>=t["margin"])
            if t["geometry_kind"] is not None:a&=gg[t["geometry_kind"]]>=t["geometry_threshold"]
            if t["radial_kind"] is not None:a&=rr[t["radial_kind"]]<=t["radial_limit"]
            c,w,u=int((a&good).sum()),int((a&bad).sum()),int((a&unk).sum())
            assert (t["correct"],t["wrong"],t["unknown"],t["known_abstention"],t["unknown_abstention"])==(c,w,u,total-c-w,nunknown-u)
        safe=[r for r in records if r["wrong"]==r["unknown"]==0]
        best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"],-r["radial_limit"]))
        assert best==group["best"];p=raw["policies"]["raw_cal" if mode=="raw" else mode]
        assert p["threshold"]==best["threshold"] and p["margin"]==best["margin"]
        if mode!="raw":assert p["geometry_kind"]==best["geometry_kind"] and p["geometry_threshold"]==best["geometry_threshold"]
        if mode in ("radial","joint"):assert p["radial_kind"]==best["radial_kind"] and p["radial_limit"]==best["radial_limit"]
        selected[mode]=dict(best=best,trials=len(records),feasible=len(safe))
    return selected

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_RADIAL" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    assert {f["seed"] for f in raw["development"]}==set(raw["development_seeds"]) and {f["seed"] for f in raw["held"]}==set(raw["reserve_seeds"])
    selected=calibration(raw);max_score=max_geometry=max_radial=0.;ticks=[0,0];totals={}
    for ix,key in enumerate(("development","held")):
        for f in raw[key]:
            ids,unit,writer=witness(f)
            for p in f["panels"]:
                expected=[ids[i] if i<len(ids) else None for i in p["order"]]
                assert expected==p["labels"] and sorted(p["order"])==list(range(f["load"]+f["load"]//4))
                obs=p["arms"]["observe" if ix==0 else "radial"]["rows"]
                for mode,a in p["arms"].items():
                    assert a["physical_ticks"]==len(expected)==len(a["rows"]);ticks[ix]+=a["physical_ticks"]
                    k=(mode,f["scenario"],p["noise"])
                    s=totals.setdefault(k,dict(known=0,unknown=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,unknown_abstention=0)) if ix else None
                    for i,(label,r) in enumerate(zip(expected,a["rows"],strict=True)):
                        inp=obs[i]["geometry_witness"]
                        if "geometry_witness" in r:assert inp==r["geometry_witness"]
                        rad,pol=verify_radial(r,ids,unit,inp,raw["policies"].get(mode))
                        score,geom=check_row(r,ids,unit,writer,inp,pol,observe=ix==0)
                        max_score=max(max_score,score);max_geometry=max(max_geometry,geom);max_radial=max(max_radial,rad)
                        if ix:
                            chosen=r["chosen_eid"]
                            if label is None:s["unknown"]+=1;s["unknown_admitted" if chosen is not None else "unknown_abstention"]+=1
                            else:s["known"]+=1;s["correct" if chosen==label else "known_abstention" if chosen is None else "wrong"]+=1
    summary=[dict(mode=k[0],scenario=k[1],noise=k[2],**v) for k,v in sorted(totals.items())];assert summary==raw["summary"]
    return dict(calibration=selected,summary=summary,max_independent_score_error=max_score,max_independent_geometry_error=max_geometry,
      max_independent_radial_error=max_radial,training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),
      dev_read_ticks=ticks[0],held_read_ticks=ticks[1])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_RADIAL_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print(result,flush=True)
if __name__=="__main__":main()
