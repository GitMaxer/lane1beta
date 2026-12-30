"""Read-only native actual candidate-column score decomposition.
Fit on source-local earlier actual training population blocks, never held.
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,dtype=np.dtype(r["dtype"])).astype(np.float64).reshape(r["shape"])
def metrics(m,base):
    return dict(n=len(m),mean=float(m.mean()),positive=int((m>0).sum()),lost_positive=int(((base>0)&(m<=0)).sum()),recovered=int(((base<=0)&(m>0)).sum()))
def margin(S,y):
    mask=np.eye(S.shape[1],dtype=bool)[y];return S[np.arange(len(y)),y]-np.max(np.where(mask,-np.inf,S),axis=1)
def analyze(path):
    history={};H=hashlib.sha256();risk=None
    for l in path.open("rb"):
        H.update(l);r=json.loads(l)
        if r["stage"]=="start":seed=r["seed"];arm=r["arm"]
        elif r["stage"]=="margin_guard"and r["role"]=="ONSET"and risk is None:
            sid=r["lesson_id"].split("-",2)[2];history[sid]=(decode(r["feature"]),r["target"])
        elif r["stage"]=="risk_snapshot":risk=r
    assert risk and len(history)==len(risk["risk"])==36
    sources=sorted(history);X=np.stack([history[s][0]for s in sources]);cols=[c["token"]for c in risk["candidate_columns"]];M=np.stack([decode(c["weight"])for c in risk["candidate_columns"]],axis=1);y=np.array([cols.index(history[s][1])for s in sources]);ctx=np.array([int(s.split("-")[1])for s in sources])
    S=X@M;orig=margin(S,y);assert np.max(np.abs(orig-[risk["risk"][s]["margin"]for s in sources]))<1e-10
    # Fit only the earlier source contexts, independently of target/score.
    pop=X[:,384:512];old=ctx<2;c=pop[old].mean(0);c/=np.linalg.norm(c);center_component=(pop@c)[:,None]*c
    z=pop-center_component;energy=np.linalg.norm(pop,axis=1);res=np.linalg.norm(z,axis=1)
    # Matched energy, uniform scalar attenuation and fixed orthogonal direction sham.
    a=np.roll(c,1);a-=float(a@c)*c;a/=np.linalg.norm(a);shamproj=(pop@a)[:,None]*a
    def equal_energy(v):
        return v*np.divide(res,np.linalg.norm(v,axis=1),out=np.zeros_like(res),where=np.linalg.norm(v,axis=1)>1e-12)[:,None]
    modes={"baseline":pop,"remove_common":z,"uniform_energy":pop*np.divide(res,energy,out=np.zeros_like(res),where=energy>1e-12)[:,None],"orthogonal_sham":equal_energy(pop-shamproj),"remove_common_unit":z*np.divide(energy,res,out=np.zeros_like(res),where=res>1e-12)[:,None],"zero_pop":np.zeros_like(pop)}
    out={}
    for k,v in modes.items():
        ss=S+(v-pop)@M[384:512];m=margin(ss,y);eos=ss[:,cols.index(50256)]
        vs_target=ss[np.arange(len(y)),y]-eos
        out[k]=dict(all=metrics(m,orig),earlier=metrics(m[old],orig[old]),later=metrics(m[~old],orig[~old]),mean_target_eos=float(vs_target.mean()),target_above_eos=int((vs_target>0).sum()),population_energy=float(np.mean(np.linalg.norm(v,axis=1)**2)))
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=seed,arm=arm,common_direction=c.tolist(),fit_source_count=int(old.sum()),independent_later_sources=int((~old).sum()),earlier_retained_energy=float(np.mean(res[old]**2)),later_retained_energy=float(np.mean(res[~old]**2)),candidate_vocabulary=cols,metrics=out,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[analyze(path)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],"earlier/later retained energy",x["earlier_retained_energy"],x["later_retained_energy"],[(k,v["all"]["positive"],v["all"]["lost_positive"],v["later"]["positive"])for k,v in x["metrics"].items()])
if __name__=="__main__":main()
