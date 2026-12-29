"""Independent actual pair score, exact output, grid and conflict audit."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

KINDS=("first_only","second_only","mean","consensus")
SCORES=(.5,.6,.7,.8,.9,1.);GAPS=(.005,.025,.05,.1,.2);GEOM=(0.,.05,.1,.2);RATIOS=(.35,.5,.65,.8,1.)
AGREE=(-1.,0.,.2,.4,.6,.8);FLOORS=(0.,.4,.6,.75)

def unpack(s,width):
    arr=np.unpackbits(np.frombuffer(bytes.fromhex(s),dtype=np.uint8),bitorder="big")
    assert len(arr)>=width and len(arr)-width<8 and not arr[width:].any()
    return arr[:width].tolist()

def bank(f):
    b=f["bank"];ids=[r["eid"] for r in b]
    assert ids==[w["eid"] for w in f["writes"]] and len(set(ids))==f["load"]
    for row,w in zip(b,f["writes"],strict=True):
        assert data_sha256(torch.tensor(row["input"],dtype=torch.float32))==w["input_sha256"]
        assert data_sha256(torch.tensor(row["ca3"],dtype=torch.float32).reshape(1,-1))==w["ca3_writer_sha256"]
    x=np.array([r["input"] for r in b],dtype=np.float64);unit=x/np.linalg.norm(x,axis=1)[:,None]
    return ids,unit,{r["eid"]:unpack(r["writer_bits"],r["writer_width"]) for r in b}

def verify_features(rank,g,rad,ids,unit,dq):
    assert [eid for eid,v in rank]==[eid for eid,v in sorted(rank,key=lambda z:(-z[1],z[0]))] and {eid for eid,v in rank}==set(ids)
    score_err=max(abs((1.-dq[ids.index(eid)])-s) for eid,s in rank);assert score_err<2e-6
    top,s=rank[0];i=ids.index(top);ds=np.sum((unit-unit[i])**2,axis=1)*.5
    rivals=[(eid,s-v,ds[ids.index(eid)]) for eid,v in rank[1:]]
    smallest=min(z[2] for z in rivals);geom_err=abs(smallest-g["min_separation"]);assert geom_err<2e-6
    valid=smallest>1e-8 and all(z[1]>0 for z in rivals)
    assert g["valid"]==valid
    if not valid:
        assert g["relative"] is None and g["bisector"] is None and not rad["valid"]
        return score_err,geom_err,0.
    ar={eid:gap/d for eid,gap,d in rivals};ab={eid:gap/math.sqrt(2*d) for eid,gap,d in rivals}
    rel=min(ar.values());bis=min(ab.values())
    assert abs(ar[g["relative_rival"]]-rel)<2e-6 and abs(ab[g["bisector_rival"]]-bis)<2e-6
    geom_err=max(geom_err,abs(g["relative"]-rel),abs(g["bisector"]-bis));assert geom_err<2e-6
    q1=float(dq[i]);q2=float(dq[ids.index(rank[1][0])]);scale=np.sort(np.delete(ds,i))
    rv=valid and len(rank)>=4 and q2>1e-8
    assert rad["valid"]==rv
    if not rv:return score_err,geom_err,0.
    checks=dict(nearest=q1/scale[0],third=q1/scale[2],query_second=q1/q2,
                nearest_scale=scale[0],third_scale=scale[2],query_second_scale=q2)
    rad_err=max(abs(rad[k]-v) for k,v in checks.items());assert rad_err<2e-6
    return score_err,geom_err,rad_err

def verify_witness(w,ids,unit):
    p=w["pair"];q1=np.array(w["first_input"],dtype=np.float64);q2=np.array(w["second_input"],dtype=np.float64)
    for k,q in (("first",q1),("second",q2)):
        assert data_sha256(torch.tensor(q,dtype=torch.float32))==p[k]["input_sha256"]
    q1=q1/np.linalg.norm(q1);q2=q2/np.linalg.norm(q2)
    d1=np.sum((unit-q1)**2,axis=1)*.5;d2=np.sum((unit-q2)**2,axis=1)*.5
    e1=verify_features(p["first"]["ranks"],p["first"]["geometry"],p["first"]["radial"],ids,unit,d1)
    e2=verify_features(p["second"]["ranks"],p["second"]["geometry"],p["second"]["radial"],ids,unit,d2)
    a=dict(p["first"]["ranks"]);b=dict(p["second"]["ranks"])
    combined=sorted(((eid,(a[eid]+b[eid])*.5) for eid in a),key=lambda q:(-q[1],q[0]))
    assert [list(x) for x in combined]==p["pooled_ranks"]
    ep=verify_features(p["pooled_ranks"],p["pooled_geometry"],p["pooled_radial"],ids,unit,(d1+d2)*.5)
    agree=abs(p["agreement"]-float(q1@q2));assert agree<2e-6
    top=combined[0][0]
    assert p["min_view_score"]==min(a[top],b[top])
    assert p["same_top"]==(p["first"]["ranks"][0][0]==p["second"]["ranks"][0][0]==top)
    assert p["valid"]==(p["first"]["geometry"]["valid"] and p["second"]["geometry"]["valid"] and p["pooled_geometry"]["valid"])
    assert p["first_sha256"]==p["first"]["input_sha256"] and p["first_tick"]==p["first"]["tick"] and p["second"]["tick"]==p["first_tick"]+1
    return tuple(max(x) for x in zip(e1,e2,ep,strict=True))+(agree,)

def features(p,k):
    if k in ("first_only","second_only"):
        r=p["first" if k=="first_only" else "second"]
        rank,g,rad=r["ranks"],r["geometry"],r["radial"]
        valid=g["valid"] and p["second"]["geometry"]["valid"] and rad["valid"]
    else:
        rank,g,rad=p["pooled_ranks"],p["pooled_geometry"],p["pooled_radial"]
        valid=p["valid"] and rad["valid"] and (k!="consensus" or p["same_top"])
    return rank[0][0],rank[0][1],rank[0][1]-rank[1][1],g["bisector"] if valid else -1.,rad["query_second"] if valid else 2.,valid,p["agreement"],p["min_view_score"]

def choose(p,policy):
    k=policy["pair_kind"];eid,score,gap,g,rad,valid,agree,view=features(p,k)
    take=valid and score>=policy["threshold"] and gap>=policy["margin"] and gap>0 and g>=policy["geometry_threshold"] and rad<=policy["radial_limit"]
    if k not in ("first_only","second_only"):take=take and agree>=policy["pair_agreement"] and view>=policy["pair_view_floor"]
    return eid if take else None

def calibration(raw):
    obs=[(label,w["pair"]) for f in raw["development"] for p in f["panels"] for label,w in zip(p["labels"],p["witnesses"],strict=True)]
    y=np.array([-2 if x=="conflict" else -1 if x is None else x for x,_ in obs]);out={}
    for k,group in raw["calibration"].items():
        a=np.array([features(p,k) for _,p in obs]);ids=a[:,0].astype(int)
        good=(y>=0)&(ids==y);bad=(y>=0)&(ids!=y);unknown=y==-1;conflict=y==-2
        nknown=int((y>=0).sum());nu=int(unknown.sum());nc=int(conflict.sum())
        records=group["trials"];ag=(-1.,) if k in ("first_only","second_only") else AGREE;vf=(0.,) if k in ("first_only","second_only") else FLOORS
        expected={(th,mg,g,r,v,f) for th in SCORES for mg in GAPS for g in GEOM for r in RATIOS for v in ag for f in vf}
        observed={(r["threshold"],r["margin"],r["geometry_threshold"],r["radial_limit"],r["pair_agreement"],r["pair_view_floor"]) for r in records}
        assert observed==expected and len(records)==len(expected)
        for t in records:
            assert t["kind"]==k
            take=(a[:,1]>=t["threshold"])&(a[:,2]>=t["margin"])&(a[:,3]>=t["geometry_threshold"])&(a[:,4]<=t["radial_limit"])&(a[:,5]>0)
            if k not in ("first_only","second_only"):take&=(a[:,6]>=t["pair_agreement"])&(a[:,7]>=t["pair_view_floor"])
            c,w,u,cf=int((take&good).sum()),int((take&bad).sum()),int((take&unknown).sum()),int((take&conflict).sum())
            assert (t["correct"],t["wrong"],t["unknown"],t["conflict"],t["known_abstention"],t["unknown_abstention"],t["conflict_abstention"])==(c,w,u,cf,nknown-c-w,nu-u,nc-cf)
        safe=[r for r in records if r["wrong"]==r["unknown"]==0 and (k in ("first_only","second_only") or r["conflict"]==0)]
        best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"],-r["radial_limit"],r["pair_agreement"],r["pair_view_floor"]))
        assert best==group["best"];policy=raw["policies"][k]
        assert policy["pair_kind"]==k and policy["radial_kind"]=="query_second" and policy["geometry_kind"]=="bisector"
        for field in ("threshold","margin","geometry_threshold","radial_limit","pair_agreement","pair_view_floor"):assert policy[field]==best[field]
        out[k]=dict(best=best,trials=len(records),feasible=len(safe))
    return out

def verify_output(r,p,snapshot,writer,expected):
    assert r["input_sha256"]==snapshot["input_sha256"] and r["tick"]==snapshot["tick"]
    assert r["target_blind"] and r["actual_output_sha256"]==r["output_sha256"] and r["chosen_eid"]==expected
    out=unpack(r["returned_bits"],r["width"])
    assert data_sha256(torch.tensor(out,dtype=torch.float32).reshape(1,-1))==r["output_sha256"]
    if expected is not None:assert out==writer[expected] and r["source"]=="attested_sensory_episode"
    else:assert out==unpack(r["raw_bits"],r["width"]) and r["source"]=="centered_cue"

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_PAIR" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    assert {f["seed"] for f in raw["development"]}==set(raw["development_seeds"]) and {f["seed"] for f in raw["held"]}==set(raw["reserve_seeds"])
    selected=calibration(raw);errors=[0.]*4;ticks=[0,0];totals={};recovery={}
    for ix,key in enumerate(("development","held")):
        for f in raw[key]:
            ids,unit,writer=bank(f);primary={}
            for p in f["panels"]:
                n=f["load"]+f["load"]//4;count=n+f["load"]//4 if p["condition"]=="independent" else n
                assert len(p["labels"])==len(p["witnesses"])==len(p["source_indices"])==count
                assert sorted(x[2] for x in p["source_indices"])==list(range(count))
                for label,w,indices in zip(p["labels"],p["witnesses"],p["source_indices"],strict=True):
                    a,b,j=indices
                    assert 0<=a<n and 0<=b<n
                    assert label==("conflict" if a!=b else ids[a] if a<f["load"] else None)
                    if j<n:assert a==b==j
                    else:assert a!=b
                    if p["condition"]=="independent":primary[(p["noise"],j)]=w["first_input"]
                    else:
                        assert w["first_input"]==primary[(p["noise"],j)]
                        if p["condition"]=="repeat":assert w["first_input"]==w["second_input"]
                    e=verify_witness(w,ids,unit);errors=[max(a,b) for a,b in zip(errors,e,strict=True)]
                for mode,a in p["arms"].items():
                    assert a["physical_ticks"]==2*count and len(a["rows"])==count;ticks[ix]+=a["physical_ticks"]
                    k=(mode,f["scenario"],p["noise"],p["condition"])
                    s=totals.setdefault(k,dict(known=0,unknown=0,conflict=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,conflict_admitted=0)) if ix else None
                    for label,w,r in zip(p["labels"],p["witnesses"],a["rows"],strict=True):
                        pair=w["pair"];eid=choose(pair,raw["policies"][mode]) if ix else None
                        verify_output(r[0],pair,pair["first"],writer,None);verify_output(r[1],pair,pair["second"],writer,eid)
                        if ix:
                            if label=="conflict":s["conflict"]+=1;s["conflict_admitted"]+=int(eid is not None)
                            elif label is None:s["unknown"]+=1;s["unknown_admitted"]+=int(eid is not None)
                            else:s["known"]+=1;s["correct" if eid==label else "known_abstention" if eid is None else "wrong"]+=1
                if ix and p["condition"]=="independent":
                    for i,(label,w) in enumerate(zip(p["labels"],p["witnesses"],strict=True)):
                        if label is None or label=="conflict":continue
                        pair=w["pair"];first=pair["first"]["ranks"][0][0];second=pair["second"]["ranks"][0][0]
                        if first==label:continue
                        r=recovery.setdefault((f["scenario"],p["noise"]),dict(first_wrong_top=0,second_true_top=0,same_wrong_top=0,pooled_true_top=0,
                            first_only_wrong_admitted=0,mean_restored_after_first_wrong=0,mean_wrong_after_first_wrong=0,consensus_correct_after_first_wrong=0))
                        r["first_wrong_top"]+=1;r["second_true_top"]+=int(second==label);r["same_wrong_top"]+=int(second==first);r["pooled_true_top"]+=int(pair["pooled_ranks"][0][0]==label)
                        fc=p["arms"]["first_only"]["rows"][i][1]["chosen_eid"];mc=p["arms"]["mean"]["rows"][i][1]["chosen_eid"];cc=p["arms"]["consensus"]["rows"][i][1]["chosen_eid"]
                        r["first_only_wrong_admitted"]+=int(fc is not None and fc!=label);r["mean_restored_after_first_wrong"]+=int(mc==label)
                        r["mean_wrong_after_first_wrong"]+=int(mc is not None and mc!=label);r["consensus_correct_after_first_wrong"]+=int(cc==label)
    s=[dict(mode=k[0],scenario=k[1],noise=k[2],condition=k[3],**v) for k,v in sorted(totals.items())];assert s==raw["summary"]
    rc=[dict(scenario=k[0],noise=k[1],**v) for k,v in sorted(recovery.items())];assert rc==raw["recovery"]
    missing=raw["unavailable"];assert missing["physical_ticks"]==len(missing["rows"])==2 and all(r["chosen_eid"] is None and r["pair"] is None for r in missing["rows"])
    return dict(calibration=selected,summary=s,recovery=rc,max_independent_score_error=errors[0],max_independent_geometry_error=errors[1],
        max_independent_radial_error=errors[2],max_independent_agreement_error=errors[3],training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),
        dev_read_ticks=ticks[0],held_read_ticks=ticks[1],unavailable_abstentions=2)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_PAIR_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print({k:v for k,v in result.items() if k not in ("summary","recovery")},flush=True)
if __name__=="__main__":main()
