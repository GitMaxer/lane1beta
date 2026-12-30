"""A4 generic covariance semantic axis scale stress (NumPy CPU)."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,json,math,resource,time
from pathlib import Path
import numpy as np

SEEDS=(211,223,227)
MODES=("additive","entangled")
IMBALANCES=("balanced","new_heavy")
PHASES=("stationary","nonstationary")
FACETS=8
RIDGE=.1
ENERGY=.98
THRESHOLDS=(.25,.35,.45,.5,.55,.65,.75)
EPS=1e-10
BLOCK=256

@dataclass(frozen=True)
class Shape:
    p:int
    levels:int
    @property
    def old_levels(self):return self.levels*3//4
    @property
    def leaves(self):return FACETS*self.levels
    @property
    def parents(self):return self.leaves//8
    @property
    def grand(self):return self.parents//4
    @property
    def labels(self):return self.leaves+self.parents+self.grand

TIERS={"small":Shape(128,16),"large":Shape(512,128)}

def available():
    with open("/proc/meminfo") as f:return int(next(l.split()[1]for l in f if l.startswith("MemAvailable:")))

def guard():
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>=600*1024 or available()<1536000:
        raise RuntimeError("RSS/shared memory limit")

def unit_rows(x):return x/np.linalg.norm(x,axis=1,keepdims=True).clip(EPS)

def design(x):
    return np.concatenate((x,np.ones((len(x),1),dtype=np.float64)),axis=1)

def build_stats(rows,*,block=BLOCK):
    """Streaming independent finite block accumulation; no full design/y copy."""
    x,y=rows;dim=x.shape[1]+1
    gram=np.zeros((dim,dim));cross=np.zeros((dim,y.shape[1]))
    for k in range(0,len(x),block):
        z=design(x[k:k+block]);t=y[k:k+block].astype(np.float64)
        gram+=z.T@z;cross+=z.T@t
    return gram,cross

def add_stats(a,b):return a[0]+b[0],a[1]+b[1]

def reggram(a):
    g=a[0].copy();g.flat[::len(g)+1]+=RIDGE;g[-1,-1]+=.001-RIDGE;return g

def root_pair(g):
    e,v=np.linalg.eigh(g)
    if e.min()<=0:raise ValueError("unconditioned Gram")
    return (v/np.sqrt(e)[None,:])@v.T,(v*np.sqrt(e)[None,:])@v.T

def spectral_axes(m,cap,forced=None):
    vals,u=np.linalg.eigh(m@m.T)
    vals=np.maximum(vals[::-1],0);u=u[:,::-1]
    total=float(vals.sum())
    if total<=EPS:raise ValueError("no semantic spectrum")
    rank=int(np.searchsorted(np.cumsum(vals),ENERGY*total)+1)
    rank=min(cap,rank,int((vals>1e-10).sum())) if forced is None else min(forced,int((vals>1e-10).sum()))
    return u[:,:rank],float(vals[:rank].sum()/total)

def canonical_q(raw):
    q,r=np.linalg.qr(raw,mode="reduced")
    if len(r) and np.min(np.abs(np.diag(r)))<1e-10:raise ValueError("degenerate axes")
    for j in range(q.shape[1]):
        k=int(np.abs(q[:,j]).argmax())
        if q[k,j]<0:q[:,j]*=-1
    return q

@dataclass(frozen=True)
class Bank:
    axes:np.ndarray
    split:int
    def __post_init__(self):
        if not np.isfinite(self.axes).all() or not np.allclose(self.axes.T@self.axes,np.eye(self.axes.shape[1]),atol=2e-8):
            raise ValueError("invalid axes")
        a=self.axes.copy();a.flags.writeable=False;object.__setattr__(self,"axes",a)
    @property
    def ids(self):return tuple((0,i)for i in range(self.split))+tuple((1,i)for i in range(self.axes.shape[1]-self.split))
    def encode(self,x):
        z=design(x);a=z@np.ascontiguousarray(self.axes[:,:self.split])
        return a if self.split==self.axes.shape[1] else np.concatenate((a,z@np.ascontiguousarray(self.axes[:,self.split:])),axis=1)

@dataclass(frozen=True)
class Model:
    bank:Bank|None
    head:np.ndarray
    @property
    def bytes(self):return self.head.nbytes+(0 if self.bank is None else self.bank.axes.nbytes)
    def predict(self,x):return (design(x) if self.bank is None else self.bank.encode(x))@self.head

def projected(bank,g,c):
    a=bank.axes
    return np.linalg.solve(a.T@g@a,a.T@c)

def initial(stats,cap,forced=None):
    g=reggram(stats);q,_=root_pair(g);u,energy=spectral_axes(q@stats[1],cap,forced)
    a=canonical_q(q@u);return Bank(a,a.shape[1]),energy

def grow(bank,stats,cap):
    g=reggram(stats);c=stats[1];q,root=root_pair(g)
    full=np.linalg.solve(g,c);a=bank.axes;old=a@projected(bank,g,c)
    residual=full-old;white=root@residual
    fraction=float(np.linalg.norm(white)**2/max(EPS,np.linalg.norm(root@full)**2))
    u,energy=spectral_axes(white,cap)
    raw=q@u;raw-=a@(a.T@raw);new=canonical_q(raw)
    return Bank(np.column_stack((a,new)),len(bank.ids)),{"appended":new.shape[1],"residual_energy":energy,"old_unexplained_energy":fraction}

def protect(bank,old,g,c,anchors,labels):
    k=len(bank.ids);base=np.zeros((k,c.shape[1]));base[:len(old.bank.ids)]=old.head
    h=bank.encode(anchors);_,s,v=np.linalg.svd(h,full_matrices=True)
    rank=int((s>s[0]*max(h.shape)*np.finfo(float).eps).sum());n=v[rank:].T
    a=bank.axes;ga=a.T@g@a;ca=a.T@c;best=np.linalg.solve(ga,ca)
    if n.shape[1]:best[:,labels]=base[:,labels]+n@np.linalg.solve(n.T@ga@n,n.T@(ca-ga@base)[:,labels])
    else:best[:,labels]=base[:,labels]
    m=Model(bank,best)
    return m,{"anchor_rank":rank,"nullity":n.shape[1],"actual_anchor_error":float(np.max(np.abs((m.predict(anchors)-old.predict(anchors))[:,labels])))}

def make_world(shape,seed,mode,imbalance,phase):
    s=shape;rng=np.random.default_rng(seed)
    d=np.zeros((s.leaves,s.p))
    for j in range(s.leaves):
        take=rng.choice(s.p,size=max(12,s.p//16),replace=False);d[j,take]=rng.uniform(.4,1.3,size=len(take))
    d=unit_rows(d);mix=rng.normal(size=(s.leaves,s.p))/np.sqrt(s.p)
    latent=rng.normal(size=(s.leaves,24));inter=rng.normal(size=(24,s.p))/np.sqrt(24*s.p)
    memberships=np.zeros((s.leaves,s.parents),dtype=bool)
    for j in range(s.leaves):memberships[j,rng.choice(s.parents,2,replace=False)]=1
    pg=np.zeros((s.parents,s.grand),dtype=bool)
    for j in range(s.parents):pg[j,[j%s.grand,(j+1)%s.grand]]=1
    seen=set()
    # Dedicated per-split RNG preserves old/external test identity across imbalance.
    kinds=("old_train","old_val","old_test","new_train","new_val","new_test","high_order","witness_a","witness_b")
    ntest=max(256,s.leaves//2)
    counts={"old_train":2*s.leaves,"old_val":ntest,"old_test":ntest,"new_train":s.leaves*(2 if imbalance=="balanced"else 8),
            "new_val":ntest,"new_test":ntest,"high_order":ntest,"witness_a":ntest,"witness_b":ntest}
    # Sample test cohorts first, then old train/val, then new train; new-heavy
    # consumes a nested superset without changing independently fixed test IDs.
    order=("old_test","new_test","high_order","witness_a","witness_b","old_val","new_val","old_train","new_train")
    combos={}
    for name in order:
        sr=np.random.default_rng(seed+1000+kinds.index(name)*43)
        out=[]
        while len(out)<counts[name]:
            if name.startswith("old"):nnew=0
            elif name=="high_order":nnew=int(sr.integers(4,FACETS+1))
            elif name.startswith("witness"):nnew=int(sr.integers(0,FACETS+1))
            else:nnew=int(sr.integers(1,4))
            c=sr.integers(0,s.old_levels,size=FACETS)
            if nnew:
                idx=sr.choice(FACETS,nnew,replace=False);c[idx]=sr.integers(s.old_levels,s.levels,size=nnew)
            line=tuple(map(int,c))
            if line not in seen:out.append(line);seen.add(line)
        combos[name]=np.array(out,dtype=np.int64)
    shift_rng=np.random.default_rng(seed+9821)
    gain=np.exp(shift_rng.normal(0,.35,size=s.p));perm=shift_rng.permutation(s.p);offset=shift_rng.uniform(0,.03,size=s.p)
    def shift(x):return np.maximum(.78*x*gain+.22*x[:,perm]+offset,0.)
    def draw(name,c):
        rg=np.random.default_rng(seed+2000+kinds.index(name)*37)
        ids=c+np.arange(FACETS)*s.levels
        x=np.zeros((len(c),s.p))
        if mode=="additive":
            strengths=rg.uniform(.8,1.2,size=(len(c),FACETS))
            for f in range(FACETS):x+=strengths[:,f,None]*d[ids[:,f]]
        else:
            for f in range(FACETS):x+=mix[ids[:,f]]
            z=np.zeros((len(c),24))
            for i in range(FACETS):
                for j in range(i+1,FACETS):z+=latent[ids[:,i]]*latent[ids[:,j]]
            x+=.18*z@inter
        noise_rng=np.random.default_rng(seed+3000+kinds.index(name)*37)
        x=np.maximum(x+(0.10 if mode=="entangled"else 0.)+noise_rng.normal(0,.035,size=x.shape),0.)
        leaf=np.zeros((len(c),s.leaves),dtype=bool);np.put_along_axis(leaf,ids,True,axis=1)
        par=np.zeros((len(c),s.parents),dtype=bool)
        for f in range(FACETS):par|=memberships[ids[:,f]]
        grand=np.zeros((len(c),s.grand),dtype=bool)
        for j in range(s.parents):grand|=par[:,j,None]&pg[j]
        y=np.concatenate((leaf,par,grand),axis=1)
        if phase=="nonstationary" and (name.startswith("new") or name=="high_order"):x=shift(x)
        return x,y,c
    rows={name:draw(name,c)for name,c in combos.items()}
    ox,oy,oc=rows["old_test"];rows["old_shift"]=(shift(ox),oy,oc)
    return rows

def f1(pred,y):
    p=pred.astype(bool);t=y.astype(bool);tp=(p&t).sum(0);fp=(p&~t).sum(0);fn=(~p&t).sum(0)
    active=t.any(0);micro=float(2*tp.sum()/max(1,2*tp.sum()+fp.sum()+fn.sum()))
    per=2*tp/np.maximum(2*tp+fp+fn,1)
    return {"micro":micro,"macro":float(per[active].mean())if active.any()else 0.,"exact":float((p==t).all(1).mean())}

def threshold(scores,y):return max(THRESHOLDS,key=lambda t:(f1(scores>=t,y)["micro"],-abs(t-.5),-t))

def sparse_counts(y):
    d=y.shape[1];counts=y.sum(0,dtype=np.uint32);co=np.zeros((d,d),dtype=np.uint32)
    for row in y:
        i=np.flatnonzero(row);co[np.ix_(i,i)]+=1
    return counts,co

def evidence_edges(old_y,new_y,witness):
    a,x=sparse_counts(old_y);b,z=sparse_counts(new_y);n=a+b;co=x+z
    mask=(n[:,None]>=4)&(n[None,:]>n[:,None])&(co==n[:,None])
    child,parent=np.nonzero(mask);raw=len(child)
    accepted=np.ones(raw,dtype=bool)
    for rows in witness:
        c,p=sparse_counts(rows)
        accepted&=(c[child]>=4)&(p[child,parent]==c[child])
    return np.column_stack((child[accepted],parent[accepted])),{"raw_edges":raw,"confirmed_edges":int(accepted.sum()),
        "count_matrix_bytes":co.nbytes}

def close(pred,edges):
    out=pred.copy()
    # fixed DAG strict train frequency; iterative monotone closure.
    for _ in range(pred.shape[1]):
        if not len(edges):break
        before=out.sum()
        # vectorized OR across potentially repeated parent indices.
        np.logical_or.at(out.T,edges[:,1],out[:,edges[:,0]].T)
        if out.sum()==before:break
    else:raise RuntimeError("closure did not settle")
    return out

def metrics(s,score,y,t,edges):
    pred=score>=t;cl=close(pred,edges)
    added=cl&~pred
    return {"leaf":f1(pred[:,:s.leaves],y[:,:s.leaves]),
        "parent":f1(pred[:,s.leaves:s.leaves+s.parents],y[:,s.leaves:s.leaves+s.parents]),
        "grand":f1(pred[:,-s.grand:],y[:,-s.grand:]),"full":f1(pred,y),"closed":f1(cl,y),
        "false_closure_additions":int((added&~y).sum()),"true_closure_additions":int((added&y).sum())}

def evaluate(s,model,rows,t,edges):
    out={}
    for name in ("old_test","old_shift","new_test","high_order"):
        x,y,_=rows[name]
        model.predict(x);times=[]
        for _ in range(3):start=time.perf_counter();score=model.predict(x);times.append(time.perf_counter()-start)
        out[name]=metrics(s,score,y,t,edges)|{"median_predict_ms":float(np.median(times))*1e3,"rows":len(x)}
    return out

def revise(stats,old_x,old_y,new_x,new_y):
    old=design(old_x[None,:])[0];new=design(new_x[None,:])[0]
    return stats[0]+np.outer(new,new)-np.outer(old,old),stats[1]+np.outer(new,new_y.astype(float))-np.outer(old,old_y.astype(float))

def run(s,seed,mode,imbalance,phase):
    guard();rows=make_world(s,seed,mode,imbalance,phase)
    xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
    xv,yv,_=rows["old_val"];xav,yav,_=rows["new_val"]
    t0=time.perf_counter();oldst=build_stats((xt,yt));newst=build_stats((xa,ya));stats=add_stats(oldst,newst);stats_ms=(time.perf_counter()-t0)*1e3
    g=reggram(stats);c=stats[1]
    t0=time.perf_counter();_old_dense=np.linalg.solve(reggram(oldst),oldst[1]);old_dense_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();dense=Model(None,np.linalg.solve(g,c));dense_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();oldbank,e=initial(oldst,min(s.p//3,192));old=Model(oldbank,projected(oldbank,reggram(oldst),oldst[1]));old_axis_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter()
    grown,growth=grow(oldbank,stats,min(s.p//4,128));reuse=Model(grown,projected(grown,g,c));reuse_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();newbank,refe=initial(stats,len(grown.ids),forced=len(grown.ids));ref=Model(newbank,projected(newbank,g,c));ref_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();protected,pr=protect(grown,old,g,c,xt[:8],yt.any(0));protect_ms=(time.perf_counter()-t0)*1e3
    before=oldbank.encode(rows["old_test"][0]);after=grown.encode(rows["old_test"][0])
    growth.update(old_rank=len(oldbank.ids),total_rank=len(grown.ids),old_energy=e,refactor_energy=refe,
        ids_exact=oldbank.ids==grown.ids[:len(oldbank.ids)],axes_exact=bool(np.array_equal(oldbank.axes,grown.axes[:,:len(oldbank.ids)])),
        coordinate_prefix_exact=bool(np.array_equal(before,after[:,:len(oldbank.ids)])))
    guard();te=time.perf_counter();edges,er=evidence_edges(yt,ya,[rows[k][1]for k in ("witness_a","witness_b")]);er["elapsed_ms"]=(time.perf_counter()-te)*1e3
    val_y=np.concatenate((yv,yav))
    out=[]
    for n,m,ms in (("dense",dense,dense_ms),("reuse",reuse,reuse_ms),("refactor",ref,ref_ms),("protected",protected,protect_ms)):
        val_score=np.concatenate((m.predict(xv),m.predict(xav)));t=threshold(val_score,val_y)
        out.append({"name":n,"threshold":t,"fit_ms_excluding_common_stats":ms,"inference_payload_bytes":m.bytes,
                    "eval":evaluate(s,m,rows,t,edges)})
        guard()
    # Actual observed row correction: fixed sensory row and label change.
    row=7;nx=xa[row].copy()*.91+.003;ny=ya[row].copy();ny[int(np.flatnonzero(ny[:s.leaves])[0])]=False
    tr=time.perf_counter();revised=revise(stats,xa[row],ya[row],nx,ny);rd=np.linalg.solve(reggram(revised),revised[1]);rp=projected(grown,reggram(revised),revised[1]);revision_ms=(time.perf_counter()-tr)*1e3
    # Independent full replay different block sizes and one corrected row.
    xx=xa.copy();yy=ya.copy();xx[row]=nx;yy[row]=ny
    tr=time.perf_counter();oracle=add_stats(build_stats((xt,yt),block=383),build_stats((xx,yy),block=383))
    od=np.linalg.solve(reggram(oracle),oracle[1]);op=projected(grown,reggram(oracle),oracle[1]);oracle_ms=(time.perf_counter()-tr)*1e3
    result={"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"shape":s.__dict__|{"labels":s.labels,"leaves":s.leaves},
        "train_rows":(len(xt),len(xa)),"growth":growth,"protection":pr,"hierarchy":er,"models":out,
        "common_stats_ms":stats_ms,"old_dense_ms":old_dense_ms,"old_axis_ms":old_axis_ms,"update_stats_payload_bytes":stats[0].nbytes+stats[1].nbytes,
        "revision":{"gram_max":float(np.max(np.abs(revised[0]-oracle[0]))),"cross_max":float(np.max(np.abs(revised[1]-oracle[1]))),
                    "dense_coef_max":float(np.max(np.abs(rd-od))),"reuse_coef_max":float(np.max(np.abs(rp-op))),
                    "update_ms":revision_ms,"full_replay_ms":oracle_ms},
        "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    guard();return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--tier",choices=tuple(TIERS),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();results=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    r=run(TIERS[a.tier],seed,mode,imbalance,phase);results.append(r)
                    print(a.tier,phase,imbalance,mode,seed,"done",r["peakRSS_KiB"],flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA4","tier":a.tier,"rows":results,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
