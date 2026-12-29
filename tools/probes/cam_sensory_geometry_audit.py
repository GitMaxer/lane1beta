"""Independent NumPy source geometry and decision audit over actual native witnesses."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256


def witness(f):
    b=f["bank"];ids=[r["eid"] for r in b]
    assert ids==[w["eid"] for w in f["writes"]] and len(set(ids))==f["load"]
    for row,w in zip(b,f["writes"],strict=True):
        assert data_sha256(torch.tensor(row["input"],dtype=torch.float32))==w["input_sha256"]
        assert data_sha256(torch.tensor(row["ca3"],dtype=torch.float32).reshape(1,-1))==w["ca3_writer_sha256"]
    x=np.array([r["input"] for r in b],dtype=np.float64);unit=x/np.linalg.norm(x,axis=1)[:,None]
    return ids,unit,{r["eid"]:r["writer_bits"] for r in b}


def check_row(r,ids,unit,writer,input_values,policy=None,observe=False):
    assert r["actual_output_sha256"]==r["output_sha256"] and r["target_blind"] and r["eligible_ids"]==ids and not r["rejected"]
    assert r["dht"] is None
    assert data_sha256(torch.tensor(input_values,dtype=torch.float32))==r["input_sha256"]
    q=np.asarray(input_values,dtype=np.float64);q=q/np.linalg.norm(q)
    vals=(unit@q).clip(-1,1)
    _,rank=next(iter(r["ranks"].items()))
    assert [eid for eid,v in rank]==[eid for eid,v in sorted(rank,key=lambda z:(-z[1],z[0]))]
    assert {eid for eid,_ in rank}==set(ids)
    score_error=max(abs(vals[ids.index(eid)]-v) for eid,v in rank)
    assert score_error<2e-6
    winner,score=rank[0];gap=score-rank[1][1]
    metric_error=0.
    if "geometry" in r:
        m=r["geometry"];i=ids.index(winner)
        # Euclidean chord squared/2 is independently equivalent to 1-cos.
        ds=np.sum((unit-unit[i])**2,axis=1)*.5
        rival=[(eid,score-v,ds[ids.index(eid)]) for eid,v in rank[1:]]
        smallest=min(z[2] for z in rival)
        metric_error=abs(smallest-m["min_separation"]);assert metric_error<2e-6
        if smallest<=1e-8:
            assert not m["valid"] and m["reason"]=="near_duplicate_anchor" and m["relative"] is None and m["bisector"] is None
        elif gap<=0:
            assert not m["valid"] and m["reason"]=="nonunique_top"
        else:
            assert m["valid"] and m["reason"]=="strict_top"
            e1,i1=min((g/d,eid) for eid,g,d in rival)
            e2,i2=min((g/math.sqrt(2*d),eid) for eid,g,d in rival)
            # Equal mathematical margins (e.g. query equals its anchor)
            # can exchange minimizer identity at FP64 roundoff. Check the
            # reported rival actually attains the independently computed min.
            values1={eid:g/d for eid,g,d in rival}
            values2={eid:g/math.sqrt(2*d) for eid,g,d in rival}
            assert abs(values1[m["relative_rival"]]-e1)<2e-6
            assert abs(values2[m["bisector_rival"]]-e2)<2e-6
            metric_error=max(metric_error,abs(e1-m["relative"]),abs(e2-m["bisector"]));assert metric_error<2e-6
    if observe:
        chosen=None;assert r["source"]=="native" and r["returned_bits"]==r["native_bits"]
    else:
        take=score>=policy["threshold"] and gap>0 and gap>=policy["margin"]
        if policy["mode"]=="geometry_admit":
            m=r["geometry"];take=take and m["valid"] and m[policy["geometry_kind"]]>=policy["geometry_threshold"]
        chosen=winner if take else None
        if chosen is None:assert r["returned_bits"]==r["raw_bits"] and r["source"]=="centered_cue"
    assert chosen==r["chosen_eid"]
    if chosen is not None:assert r["returned_bits"]==writer[chosen] and r["source"]=="attested_sensory_episode"
    assert data_sha256(torch.tensor(r["returned_bits"],dtype=torch.float32).reshape(1,-1))==r["output_sha256"]
    return score_error,metric_error


def calibration(raw):
    obs=[(label,r) for f in raw["development"] for p in f["panels"] for label,r in zip(p["labels"],p["arms"]["observe"]["rows"],strict=True)]
    y=np.array([-1 if label is None else label for label,_ in obs])
    ranks=[r["ranks"]["geometry_observe"] for _,r in obs]
    eid=np.array([r[0][0] for r in ranks]);s=np.array([r[0][1] for r in ranks]);g=np.array([r[0][1]-r[1][1] for r in ranks])
    out={}
    ths=(.5,.6,.7,.75,.8,.85,.9,.95,1.);margins=(0.,.005,.01,.025,.05,.1,.15,.2,.3)
    for k,levels in (("raw",(0.,)),("relative",(.1,.2,.3,.4,.5,.65,.8,1.)),("bisector",(.03,.05,.08,.1,.15,.2,.3,.4))):
        group=raw["calibration"][k];rows=group["trials"]
        expected={(th,m,level) for th in ths for m in margins for level in levels if k=="raw" or m>=.005}
        assert {(r["threshold"],r["margin"],r["geometry_threshold"]) for r in rows}==expected and len(rows)==len(expected)
        v=np.array([r["geometry"][k] if r["geometry"]["valid"] else -1. for _,r in obs]) if k!="raw" else None
        for t in rows:
            assert t["kind"]==k
            a=(s>=t["threshold"])&(g>0)&(g>=t["margin"])
            if v is not None:a&=v>=t["geometry_threshold"]
            assert (t["correct"],t["wrong"],t["unknown"],t["known_abstention"],t["unknown_abstention"])==(
                int((a&(y==eid)).sum()),int((a&(y>=0)&(y!=eid)).sum()),int((a&(y<0)).sum()),
                int((~a&(y>=0)).sum()),int((~a&(y<0)).sum()))
        safe=[r for r in rows if r["wrong"]==r["unknown"]==0]
        best=max(safe,key=lambda r:(r["correct"],r["threshold"],r["margin"],r["geometry_threshold"]))
        assert best==group["best"]
        policy=raw["policies"]["raw_cal" if k=="raw" else k]
        assert policy["threshold"]==best["threshold"] and policy["margin"]==best["margin"]
        if k!="raw":assert policy["geometry_kind"]==k and policy["geometry_threshold"]==best["geometry_threshold"]
        out[k]=dict(best=best,trials=len(rows),feasible=len(safe))
    return out


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SENSORY_GEOMETRY" and not raw["G3_tested"] and not raw["release_permitted"]
    assert set(raw["development_seeds"]).isdisjoint(raw["reserve_seeds"])
    assert {f["seed"] for f in raw["development"]}==set(raw["development_seeds"]) and {f["seed"] for f in raw["held"]}==set(raw["reserve_seeds"])
    selected=calibration(raw);max_score=max_metric=0.;totals={};ticks=[0,0]
    for ix,key in enumerate(("development","held")):
        for f in raw[key]:
            ids,unit,writer=witness(f)
            for p in f["panels"]:
                expected=[ids[i] if i<len(ids) else None for i in p["order"]]
                assert expected==p["labels"] and sorted(p["order"])==list(range(f["load"]+f["load"]//4))
                obs=p["arms"]["observe" if ix==0 else "relative"]["rows"]
                for mode,a in p["arms"].items():
                    assert a["physical_ticks"]==len(expected)==len(a["rows"]);ticks[ix]+=a["physical_ticks"]
                    k=(mode,f["scenario"],p["noise"])
                    s=totals.setdefault(k,dict(known=0,unknown=0,correct=0,wrong=0,known_abstention=0,unknown_admitted=0,unknown_abstention=0)) if ix else None
                    for i,(label,r) in enumerate(zip(expected,a["rows"],strict=True)):
                        inp=obs[i]["geometry_witness"]
                        if "geometry_witness" in r:assert inp==r["geometry_witness"]
                        e,m=check_row(r,ids,unit,writer,inp,raw["policies"].get(mode),observe=ix==0)
                        max_score=max(max_score,e);max_metric=max(max_metric,m)
                        if ix:
                            chosen=r["chosen_eid"]
                            if label is None:s["unknown"]+=1;s["unknown_admitted" if chosen is not None else "unknown_abstention"]+=1
                            else:s["known"]+=1;s["correct" if chosen==label else "known_abstention" if chosen is None else "wrong"]+=1
    summary=[dict(mode=k[0],scenario=k[1],noise=k[2],**v) for k,v in sorted(totals.items())];assert summary==raw["summary"]
    f=raw["near_duplicate"];ids,unit,writer=witness(f);near=0
    for mode,a in f["arms"].items():
        assert a["physical_ticks"]==2
        pol=dict(mode="geometry_admit",threshold=0.,margin=.005,geometry_kind=mode,geometry_threshold=0.)
        for r in a["rows"]:
            e,m=check_row(r,ids,unit,writer,r["geometry_witness"],pol)
            max_score=max(max_score,e);max_metric=max(max_metric,m)
            assert r["geometry"]["reason"]=="near_duplicate_anchor" and r["chosen_eid"] is None;near+=1
    return dict(calibration=selected,summary=summary,max_independent_score_error=max_score,max_independent_geometry_error=max_metric,
        training_writes=sum(f["load"] for f in raw["development"]+raw["held"]),dev_read_ticks=ticks[0],held_read_ticks=ticks[1],
        near_duplicate_writes=f["load"],near_duplicate_abstentions=near)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());result=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SENSORY_GEOMETRY_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),**result),f,indent=2,allow_nan=False)
    print(result,flush=True)
if __name__=="__main__":main()
