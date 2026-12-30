"""Actual source-local training geometry transport through CA3, Mesh and SLL.
Read-only data analysis. No held feature reconstruction nor new model weights.
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
SLICES={"onset_full":slice(0,516),"afferent":slice(0,64),"history":slice(64,128),"transition":slice(128,384),"population":slice(384,512),"rates":slice(512,516)}
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
    x=base64.b64decode(r["b64"],validate=True)
    assert sha(x)==r["sha256"]
    return np.frombuffer(x,dtype=np.dtype(r["dtype"])).reshape(r["shape"]).astype(np.float64)
def summarize(v):
    if not len(v):return dict(n=0)
    return dict(n=len(v),mean=float(np.mean(v)),abs_mean=float(np.abs(v).mean()),mean_squared=float(np.mean(v*v)),near_1=int((v>.95).sum()),abs_near_1=int((np.abs(v)>.95).sum()),exact_1=int((v>1-1e-10).sum()),p10=float(np.quantile(v,.1)),p90=float(np.quantile(v,.9)))
def analysis(bank):
    ss=sorted(bank);meta=[bank[s]for s in ss];anchor=[tuple(r["key"])for r in meta];ctx=[r["context"]for r in meta];targets=[r["target"]for r in meta]
    i,j=np.triu_indices(len(ss),1);same=np.array([anchor[a]==anchor[b]for a,b in zip(i,j)]);same_ctx=np.array([ctx[a]==ctx[b]for a,b in zip(i,j)]);same_y=np.array([targets[a]==targets[b]for a,b in zip(i,j)])
    results={}
    for name in ("q","native_mesh","transmitted","presented",*SLICES):
        X=np.stack([r[name] if name not in SLICES else r["feature"][SLICES[name]] for r in meta])
        norm=np.linalg.norm(X,axis=1);valid=norm>1e-12;U=X/np.maximum(norm[:,None],1e-12);G=U@U.T;v=G[i,j]
        pairs=valid[i]&valid[j];z=U[valid]
        sing=np.linalg.svd(z,compute_uv=False);ev=sing*sing
        effective=float(ev.sum()**2/(ev@ev))if len(ev)and ev@ev else 0.
        assert np.all(np.isfinite(v))
        results[name]=dict(rows=len(X),zero_rows=int((~valid).sum()),effective_rank=effective,mean_energy=float(np.mean(norm*norm)),rank=int(np.linalg.matrix_rank(z))if len(z)else 0,
            same_anchor_other_context=summarize(v[pairs&same&~same_ctx]),same_context_other_anchor=summarize(v[pairs&same_ctx&~same]),other_context_other_anchor=summarize(v[pairs&~same_ctx&~same]),same_target=summarize(v[pairs&same_y]),different_target=summarize(v[pairs&~same_y]),same_anchor_other_context_different_target=summarize(v[pairs&same&~same_ctx&~same_y]))
    return results
def read(path):
    H=hashlib.sha256();cleanup={};transport={};scores={};first={};last={};held=[];start=None;terminal=None
    with path.open("rb")as f:
        for l in f:
            H.update(l);r=json.loads(l);stage=r["stage"]
            if stage=="start":start=r;decl={x["source_id"]:x for x in r["source_declaration"]}
            elif stage=="relation_cleanup"and r["event_leaf"]["training"]and r["source_proposal"]:
                cleanup[r["source"]]=r
            elif stage=="relation_token_transport"and r["pos"]==0:transport[r["source"]]=r
            elif stage=="relation_token_result"and r["pos"]==0:scores[r["source"]]=r
            elif stage=="margin_guard"and r["role"]=="ONSET":
                sid=r["lesson_id"].split("-",2)[2];d=decl[sid];a=cleanup[sid];t=transport[sid];b=scores[sid]
                assert a["source"]==t["source"]==b["source"]==sid and b["eventful"] and not t["target_input"]
                feature=decode(r["feature"]);q=decode(a["event_leaf"]["geometry"])
                assert len(feature)==516 and len(q)==64 and a["event_leaf"]["stable_key"]==d["address"]
                rec=dict(key=d["address"],context=d["context"]["literal"],target=r["target"],feature=feature,q=q,native_mesh=decode(t["native_mesh"]),transmitted=decode(t["actual_transmitted"]),presented=decode(b["actual_presented"]),wave=int(r["lesson_id"].split("-")[0][4:]))
                first.setdefault(sid,rec);last[sid]=rec
            elif stage=="panel" and r["tag"] in ("phase-4","phase-5","B","rehearsal"):
                held.append(dict(tag=r["tag"],key=r["key"],exact=r["exact"],eventful=r["ranks"][0]["eventful"]if r["ranks"]else False))
            elif stage=="terminal":terminal=r
    assert start is not None and terminal and terminal["status"]=="COMPLETE" and set(first)==set(last)
    print(path.name,len(first),flush=True)
    stability={}
    for block,sl in SLICES.items():
        v=[]
        for sid in first:
            a=first[sid]["feature"][sl];b=last[sid]["feature"][sl];norm=np.linalg.norm(a)*np.linalg.norm(b)
            if norm>1e-12:v.append(float(a@b/norm))
        stability[block]=summarize(np.array(v))
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=start["seed"],regime=start.get("regime"),arm=start.get("arm"),first=analysis(first),last=analysis(last),first_last_same_source_stability=stability,scored_sources=len(last),held_metrics={t:dict(n=sum(r["tag"]==t for r in held),exact=sum(r["tag"]==t and r["exact"]for r in held),eventful=sum(r["tag"]==t and r["eventful"]for r in held))for t in sorted({r["tag"]for r in held})},execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[read(path)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
