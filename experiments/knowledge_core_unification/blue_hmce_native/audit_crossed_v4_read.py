#!/usr/bin/env python3
"""Independent exact native V4 read evidence and V3 credit-basis fit/cal/held.

No update proposals are executed. Actual causal tick/full-vocab evidence and
literal crossed-factor pair metrics are separated from detached V3 basis.
"""
import argparse,base64,collections,dataclasses,gzip,hashlib,json
from pathlib import Path
import numpy as np
import audit_native_v2 as base
import crossed_panel as v4
import crossed_v4_adapter as v
from typed_credit_basis import TypedCreditBasis,null

def run(path):
    base.parse=v4.parse
    f=gzip.open(path,"rt")if str(path).endswith(".gz")else open(path)
    with f:rows=[json.loads(l)for l in f if l.strip()]
    start=rows[0];base.req(start["scope"].startswith("V4 prospective read-only")and start["runtime"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71","exact read-only pinned owner")
    sources,cert=v.compact("A");source={s.source_id:s for s in sources}
    base.req(json.dumps(start["source_certificate"],sort_keys=True)==json.dumps(cert,sort_keys=True) and len(source)==120,"prospective compact source certificate")
    decl={r["source"]:r for r in start["sources"]}
    base.req(all(r["raw"].encode()==source[k].raw and r["raw_sha"]==source[k].digest and r["split"]==source[k].split for k,r in decl.items()),"actual exact raw source inventory")
    out={};restored=0;free_ticks=0;score_count=0;joined=0;read_basis={};group=collections.defaultdict(dict);witnesses=collections.defaultdict(list);pairs={}
    for r in rows[1:]:
        st=r["stage"]
        base.req(st not in("training","writer","dose_summary","ca3_write"),"unexpected native training in read-only panel")
        if st=="arm_restored":
            base.req(r["owner"]==start["owner"] and r["W"]==start["W"]and not r["clock"],"exact read-only owner restore");restored+=1
        if st!="panel":continue
        base.req(r["owner_after"]==start["owner"] and r["W_after"]==start["W"] and r["expected"]is None and r["exact"]is None,"teacher-free exact owner receipt")
        s=source[r["key"]];base.req(r["split"]==s.split,"actual source split")
        g=base.receipt_geometry(r["geometry"],r["events"],dict(source_id=s.source_id,raw=s.prompt,raw_sha=s.digest),r["mode"])
        q=[base.score(q)for q in r["ranks"]];score_count+=len(q)
        phys=[x for x in r["events"]if x["stage"]=="physical"]
        base.req(len(phys)==r["actual"]["physical_ticks"] and all(b["tick"]==a["tick"]+1 for a,b in zip(phys,phys[1:])),"complete actual free frames")
        free_ticks+=len(phys)
        if r["tag"]!="pre-first":continue
        base.req(g is not None,"prospective scoped read");joined+=1
        dec=[x for x in r["events"]if x["stage"]=="decoder_component"and x["pos"]==0];ranks=[x for x in r["ranks"]if x["position"]==0]
        if len(dec)!=1 or len(ranks)!=1:continue
        t=dec[0];z=ranks[0];x=base.unpack(t["read"]).astype(np.float32)
        base.req(x.shape==(516,) and np.isfinite(x).all(),"actual native read dimension")
        last=[x for x in phys if x["position"]==0 and not x["prep"]];last=last[-1]if last else None
        w=v4.read_witness(s,x,bool(z["eventful"]),f"v4-native-{start['seed']}-{r['mode']}-{s.digest}-{z['score_f32_sha256']}")
        witnesses[r["mode"]].append(w)
        group[r["mode"]][s.source_id]=dict(raw=g["raw"],actual=g["actual"],selected=g["selected"],post_base=g["post_base"],post_actual=g["post_actual"],presented=t["presented"],read=t["read"],spikes=last["spikes"]if last else None,mesh=last["mesh"]if last else None,score=z["score_f32_sha256"],eventful=z["eventful"],winner=z.get("winner"),read_sha=w.read_sha,witness_sha=w.receipt_sha())
    for m,rs in group.items():
        basis=TypedCreditBasis(seed=start["seed"]);held=[]
        for w in witnesses[m]:
            if w.split=="heldout":held.append(w)
            else:basis.observe(w)
        fit=basis.fit();held_obs=collections.Counter();hold_geom={}
        for factor,model in basis._fit.items():
            h=[]
            for w in held:
                for mode in("selective","norm_sham","direction_sham"):
                    p=basis.propose(w,factor,mode);held_obs[f"{factor}:{mode}:{p.status}"]+=1
                x=w.read.astype(float);n=np.linalg.norm(x);res=null(x.reshape(1,-1),model.nuisance)[0]
                h.append(dict(source=w.source_id,eventful=w.eventful,norm=float(n),nuisance_null_ratio=float(np.linalg.norm(res)/max(n,1e-12)),factor_capture_ratio=float(np.linalg.norm(model.q.T@res)/max(n,1e-12))))
            hold_geom[factor]=h
        read_basis[m]=dict(summary=fit,witnesses=[dict(source=w.source_id,split=w.split,eventful=w.eventful,sha=w.receipt_sha(),read_sha=w.read_sha)for w in witnesses[m]],held_proposal_status=dict(held_obs),held_detached_diagnostics=hold_geom)
        by_split={}
        for split,spl in cert["splits"].items():
            vals={}
            for factor,p in spl["pair_coverage"].items():
                matched=[(rs[a],rs[b])for a,b in p["pair_sources"]if a in rs and b in rs]
                pair_vectors={}
                for field in("raw","actual","selected","post_base","post_actual","presented","spikes","mesh","read"):
                    tmp=[]
                    for a,b in matched:
                        if a[field]is None or b[field]is None:continue
                        x,y=base.unpack(a[field]).reshape(-1),base.unpack(b[field]).reshape(-1)
                        if not np.linalg.norm(x)or not np.linalg.norm(y):continue
                        tmp.append((a[field]["sha256"]==b[field]["sha256"],float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y)))))
                    if tmp:pair_vectors[field]=dict(n=len(tmp),exact=sum(q[0]for q in tmp),median_cos=float(np.median([q[1]for q in tmp])))
                vals[factor]=dict(source_pairs=len(p["pair_sources"]),present_pairs=len(matched),both_eventful=sum(a["eventful"]and b["eventful"]for a,b in matched),score_hash_equal=sum(a["score"]==b["score"]for a,b in matched),winner_equal=sum(a["winner"]==b["winner"]for a,b in matched),vectors=pair_vectors)
            by_split[split]=vals
        pairs[m]=by_split
    return dict(scope="exact crossed native reads, detached V3 basis; no native teacher/update or acquisition claim",seed=start["seed"],terminal=rows[-1].get("status"),native_free_ticks=free_ticks,score_receipts=score_count,actual_geometry_joins=joined,restored_arms=restored,actual_read_counts={m:len(rs)for m,rs in group.items()},pair_metrics=pairs,typed_credit_basis=read_basis)

def main():
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print({k:v for k,v in d.items()if k not in("pair_metrics","typed_credit_basis")})
    for m,r in d["typed_credit_basis"].items():print(m,{k:(v["qualified"],v["cal_capture"],v["sham_capture"],v["reasons"])for k,v in r["summary"]["factors"].items()})
if __name__=="__main__":main()
