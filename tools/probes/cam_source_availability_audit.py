"""Independent NumPy verification of archived native availability experiment."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["geometry"]==[4,256,2] and f["initial_restored"]
        assert len(f["chronology"])==len(f["records"])==16
        train=set(f["train_keys"]);held=set(f["held_keys"])
        assert train.isdisjoint(held)
        w=np.asarray(f["start_projector"],np.float64)
        eos=f["eos_id"];halt=f["halt_id"];assert eos!=halt
        for mode,a in f["arms"].items():
            assert {r["key"] for r in a["fit"]}==train and {r["key"] for r in a["before"]}==held
            frames=0;zones=set();ticks=0;rollouts=0
            W=np.asarray(a["projector"],np.float64)
            for r in a["fit"]+a["before"]+a["after"]+a["controls"]:
                rollouts+=1
                assert len(r["warm"])==4
                assert len({v["q_sha"] for v in r["warm"]})==1
                assert all(b["tick"]==p["tick"]+1 and b["token_index"]==p["token_index"]+int(r["token_events"]) for p,b in zip(r["warm"],r["warm"][1:]))
                ticks+=4+r["free"]["physical_ticks"]
                if r["conditional"]:
                    ticks+=r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"]
                wr=w if r in a["fit"] or r in a["before"] else W
                assert len(r["cues"])==len(r["observed"])+len(r["conditional"])
                for o,c in zip(r["observed"]+r["conditional"],r["cues"],strict=True):
                    assert o["pos"]==c["position"] and o["sources"]==c["source_ids"]
                    assert set(o["sources"])<=set(r["decision"]["allowed_ids"])
                    assert c["supported"]==bool(o["sources"] and o["episodic_norm"]>1e-8)
                    if c["position"]!=0 or c["mode"]=="native":
                        assert c["before"]==c["after"] and c["displacement"]==0
                    elif c["gain"]==1:
                        assert abs(c["displacement"]-(2-2**.5)**.5)<2e-6
                    assert len(o["ticks"])>0 and o["ticks"]==list(range(o["ticks"][0],o["ticks"][-1]+1))
                    if o["eventful"]:
                        assert np.max(np.abs(np.asarray(o["feature"],np.float64)@wr-np.asarray(o["logits"])))<2e-5
                if r["conditional"]:
                    assert r["conditional"][1]["prefix"]==[r["target"]]
                    assert r["conditional"][0]["feature_sha256"]==r["observed"][0]["feature_sha256"]
                free=r["free"];ids=free["decision_ids"]
                assert all(d["eventful"] for d in free["raw_decisions"]) or not free["completed_correct"]
                assert free["completed_correct"]==bool(ids==[r["target"],eos] and free["learned_eos"] and not free["eventless_decisions"])
                for o,d in zip(r["observed"],free["raw_decisions"],strict=True):
                    assert o["eventful"]==d["eventful"] and o["logits_sha256"]==d["raw_logits_sha256"]
                    if o["eventful"]:assert int(o["vocab"][np.argmax(o["logits"])])==d["argmax"]
                    assert [x["tick_id"] for x in d["delivery"]["frames"]]==o["ticks"]
                    for frame in d["delivery"]["frames"]:
                        assert frame["destination_cells"]==256 and len(frame["active_zones"])<=2
                        zones.update(frame["active_zones"]);frames+=1
            fit={(r["key"],r["world"]):r for r in a["fit"]}
            vocab=a["fit"][0]["observed"][0]["vocab"]
            W=np.asarray(a["projector"],np.float64);u=a["update"]
            cert=None
            geometry=[]
            for key in sorted(train):
                g=[fit[key,world] for world in ("A","B","conflict","unknown")]
                x=np.asarray([r["conditional"][0]["feature"] for r in g],np.float64)
                t=np.asarray([r["conditional"][1]["feature"] for r in g[:2]],np.float64)
                _,sv,vh=np.linalg.svd(t,full_matrices=False)
                q=vh[:int((sv>max(1e-10,sv.max()*1e-7)).sum())].T
                xp=x-(x@q)@q.T
                geometry.append(dict(key=key,complete_support=all(r["cues"][0]["supported"] for r in g[:2]),
                    known_invalid_min_distance=float(min(np.linalg.norm(xp[i]-xp[j]) for i in (0,1) for j in (2,3))),
                    known_pair_distance=float(np.linalg.norm(xp[0]-xp[1])),
                    invalid_pair_distance=float(np.linalg.norm(xp[2]-xp[3])),
                    projected_energy_fraction=float(np.sum(xp*xp)/max(1e-30,np.sum(x*x)))))
            if u is not None:
                X=[];Y=[];T=[]
                for j,world,pos in a["selected"]:
                    r=fit[j,world];o=r["conditional"][pos]
                    assert o["eventful"] and j in train
                    X.append(o["feature"]);Y.append(vocab.index(r["target"] if pos==0 else eos))
                    if pos==1:assert r["expected"] is None and r["target"]==halt
                for j,world,pos in a["protected"]:
                    r=fit[j,world];assert pos==1 and r["expected"] is not None and r["conditional"][pos]["argmax"]==eos
                    T.append(r["conditional"][pos]["feature"])
                X=np.asarray(X,np.float64);T=np.asarray(T,np.float64);Y=np.asarray(Y)
                assert len(X) in (6,12) and len(T)==len(X)//3 and u["constraints"]==len(X)*(len(vocab)-1)
                assert {j for j,_,_ in a["selected"]}=={j for j,_,_ in a["protected"]}
                for key in {j for j,_,_ in a["selected"]}:
                    assert len([r for r in a["selected"] if r[0]==key])==6
                _,s,vh=np.linalg.svd(T,full_matrices=False)
                Q=vh[:int((s>max(1e-10,s.max()*1e-7)).sum())].T
                XP=X-(X@Q)@Q.T
                rows=[(i,int(y),j) for i,y in enumerate(Y) for j in range(len(vocab)) if j!=y]
                lam=np.asarray(u["simplex_weights"],np.float64)
                assert len(lam)==len(rows) and np.all(lam>=0) and abs(lam.sum()-1)<1e-10
                g=[];dual=np.zeros_like(w);z=X@w
                for l,(i,y,j) in zip(lam,rows,strict=True):
                    g.append(z[i,y]-z[i,j]);dual[:,y]+=l*XP[i];dual[:,j]-=l*XP[i]
                upper=float(lam@np.asarray(g)+u["radius"]*np.linalg.norm(dual))
                assert abs(upper-u["dual_upper"])<1e-7
                actual=W-w
                if u["actual_projector_atomic_writes"]:
                    margins=[(X@W)[i,y]-(X@W)[i,j] for i,y,j in rows]
                    assert u["status"]=="certified_feasible" and min(margins)>=u["margin"]
                    assert np.linalg.norm(actual)<=u["radius"] and np.max(np.abs(T@actual))<=1e-5
                    assert len(a["after"])==16
                else:
                    assert np.array_equal(W,w) and not a["after"] and not a["controls"]
                    if u["status"]=="certified_infeasible":assert upper<u["margin"]
                assert u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0
                cert=dict(fit_keys=sorted({j for j,_,_ in a["selected"]}),status=u["status"],upper=upper,lower=u["native_fp32_primal_lower"],writes=u["actual_projector_atomic_writes"],
                          dual_gap=u["duality_gap"],terminal_drift=u["native_fp32_terminal_max_logit_drift"])
            else:assert np.array_equal(W,w) and not a["after"]
            def metrics(rows):
                known=[r for r in rows if r["expected"] is not None]
                invalid=[r for r in rows if r["expected"] is None]
                pairs={r["key"]:[z for z in known if z["key"]==r["key"]] for r in known}
                pairs={k:v for k,v in pairs.items() if {r["world"] for r in v}=={"A","B"}}
                return dict(known_n=len(known),known_pairs=len(pairs),both_known_correct=sum(all(r["free"]["completed_correct"] for r in v) for v in pairs.values()),known_correct=sum(r["free"]["completed_correct"] for r in known),
                    known_supported=sum(r["cues"][0]["supported"] for r in known),
                    false_halt=sum(r["free"]["decision_ids"]==[halt,eos] for r in known),
                    invalid_n=len(invalid),explicit_halt_eos=sum(r["free"]["completed_correct"] for r in invalid),
                    invalid_empty=sum(r["free"]["empty"] for r in invalid),
                    invalid_other_nonempty=sum(not r["free"]["empty"] and not r["free"]["completed_correct"] for r in invalid),
                    known_terminal_eos=sum(r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos for r in known if r["conditional"]),
                    invalid_terminal_eos=sum(r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos for r in invalid if r["conditional"]))
            results.append(dict(seed=f["seed"],mode=mode,rollouts=rollouts,physical_ticks=ticks,decoder_frames=frames,active_zones=sorted(zones),certificate=cert,fit_geometry=geometry,fit_pre=metrics(a["fit"]),held_pre=metrics(a["before"]),
                                fit_post=metrics([r for r in a["after"] if r["key"] in train]),
                                held_post=metrics([r for r in a["after"] if r["key"] in held]),
                                controls={k:metrics([r for r in a["controls"] if pred(r)]) for k,pred in (
                                    ("inverted",lambda r:r["cues"][0]["mode"]=="inverted"),
                                    ("constant",lambda r:r["cues"][0]["mode"]=="constant"),
                                    ("native_cue",lambda r:r["cues"][0]["mode"]=="native"),
                                    ("clock_hold",lambda r:not r["token_events"]),
                                    ("strict_bucket",lambda r:r["bucket_mode"]=="native"),
                                    ("future",lambda r:r["world"]=="future"))}))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SOURCE_AVAILABILITY_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],r["certificate"],r["held_pre"],r["held_post"])
if __name__=="__main__":main()
