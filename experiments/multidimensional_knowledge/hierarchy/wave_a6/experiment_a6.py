"""Wave A6: local covariance-conditioned sparse prototypes and open-set evidence."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,json,math,sys,time,resource
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"wave_a4"),str(root/"wave_a5")]
from experiment_a4 import (TIERS,MODES,IMBALANCES,PHASES,FACETS,EPS,RIDGE,build_stats,add_stats,reggram,
                           canonical_q,Model,design,f1,evidence_edges,close,guard)
from experiment_a5 import (groups,balanced_initial,make_mixed,calibration_groups,MEMORY_BUDGET)
S=TIERS["large"]
SEEDS=(263,269,277)
OLD=96
KNOWN=120
RARE=tuple(range(96,100))
UNKNOWN_VAL=tuple(range(120,124))
UNKNOWN_TEST=tuple(range(124,128))
KOLD=192
KNEW=128
KEEP=176


def make_world(seed,mode,imbalance,phase):
    s=S;rng=np.random.default_rng(seed)
    d=np.zeros((s.leaves,s.p))
    for j in range(s.leaves):
        take=rng.choice(s.p,max(12,s.p//16),replace=False);d[j,take]=rng.uniform(.4,1.3,size=len(take))
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    mix=rng.normal(size=(s.leaves,s.p))/np.sqrt(s.p)
    latent=rng.normal(size=(s.leaves,24));inter=rng.normal(size=(24,s.p))/np.sqrt(24*s.p)
    memberships=np.zeros((s.leaves,s.parents),dtype=bool)
    for j in range(s.leaves):memberships[j,rng.choice(s.parents,2,replace=False)]=1
    pg=np.zeros((s.parents,s.grand),dtype=bool)
    for j in range(s.parents):pg[j,[j%s.grand,(j+1)%s.grand]]=1
    seen=set();splits={}
    order=("old_test","new_test","high_order","rare_test","unknown_test","unknown_val",
           "witness_a","witness_b","old_val","new_val","old_train","new_train")
    ntest=512
    def candidate(rg,name):
        if name.startswith("old"):return rg.integers(0,OLD,size=FACETS)
        c=rg.integers(0,OLD,size=FACETS)
        if name.startswith("unknown"):
            nu=int(rg.integers(1,3));idx=rg.choice(FACETS,nu,replace=False)
            choices=UNKNOWN_VAL if name=="unknown_val"else UNKNOWN_TEST
            other=[i for i in range(FACETS)if i not in idx]
            for i in other:
                if rg.random()<.35:c[i]=int(rg.integers(OLD,KNOWN))
            c[idx]=rg.choice(choices,size=nu)
            return c
        nn=int(rg.integers(4,FACETS+1))if name in ("high_order","rare_test")else int(rg.integers(1,4))
        if name.startswith("witness"):nn=int(rg.integers(0,FACETS+1))
        if nn:
            idx=rg.choice(FACETS,nn,replace=False);c[idx]=rg.integers(100,KNOWN,size=nn)if name=="new_train"else rg.integers(OLD,KNOWN,size=nn)
            if name=="rare_test":c[idx[0]]=rg.choice(RARE)
        return c
    for name in order:
        rg=np.random.default_rng(seed+1000+order.index(name)*43)
        n=ntest if "train" not in name else 2*s.leaves if name=="old_train"or imbalance=="balanced"else 8*s.leaves
        out=[]
        if name=="new_train":
            for facet in range(FACETS):
                for value in RARE:
                    while sum(q[facet]==value for q in out)<4:
                        c=rg.integers(0,OLD,size=FACETS);c[facet]=value
                        # Additional common new observations permitted, no other rare.
                        for j in range(FACETS):
                            if j!=facet and rg.random()<.18:c[j]=int(rg.integers(100,KNOWN))
                        q=tuple(map(int,c))
                        if q not in seen:out.append(q);seen.add(q)
        while len(out)<n:
            q=tuple(map(int,candidate(rg,name)))
            if q not in seen:out.append(q);seen.add(q)
        splits[name]=np.array(out,dtype=np.int64)
    shift_rng=np.random.default_rng(seed+9821)
    gain=np.exp(shift_rng.normal(0,.35,size=s.p));perm=shift_rng.permutation(s.p);offset=shift_rng.uniform(0,.03,size=s.p)
    def shift(x):return np.maximum(.78*x*gain+.22*x[:,perm]+offset,0.)
    def draw(name,c):
        rg=np.random.default_rng(seed+2000+order.index(name)*37)
        ids=c+np.arange(FACETS)*s.levels;x=np.zeros((len(c),s.p))
        if mode=="additive":
            strengths=rg.uniform(.8,1.2,size=(len(c),FACETS))
            for f in range(FACETS):x+=strengths[:,f,None]*d[ids[:,f]]
        else:
            for f in range(FACETS):x+=mix[ids[:,f]]
            z=np.zeros((len(c),24))
            for i in range(FACETS):
                for j in range(i+1,FACETS):z+=latent[ids[:,i]]*latent[ids[:,j]]
            x+=.18*z@inter
        noise_rng=np.random.default_rng(seed+3000+order.index(name)*37)
        x=np.maximum(x+(0.10 if mode=="entangled"else 0.)+noise_rng.normal(0,.035,size=x.shape),0.)
        leaf=np.zeros((len(c),s.leaves),dtype=bool);np.put_along_axis(leaf,ids,True,axis=1)
        par=np.zeros((len(c),s.parents),dtype=bool)
        for f in range(FACETS):par|=memberships[ids[:,f]]
        grand=np.zeros((len(c),s.grand),dtype=bool)
        for j in range(s.parents):grand|=par[:,j,None]&pg[j]
        y=np.concatenate((leaf,par,grand),axis=1)
        if phase=="nonstationary" and (name.startswith("new") or name in ("high_order","rare_test","unknown_test","unknown_val")):x=shift(x)
        return x,y,c
    rows={name:draw(name,c)for name,c in splits.items()}
    ox,oy,oc=rows["old_test"];rows["old_shift"]=(shift(ox),oy,oc)
    return rows


@dataclass(frozen=True)
class LocalStats:
    count:np.ndarray
    raw_sum:np.ndarray
    n:int
    total:np.ndarray
    xx:np.ndarray
    def freeze(self):
        for a in (self.count,self.raw_sum,self.total,self.xx):a.flags.writeable=False
        return self
    @property
    def bytes(self):return self.count.nbytes+self.raw_sum.nbytes+self.total.nbytes+self.xx.nbytes

def local_stats(x,y,block=256):
    leaf=y[:,:S.leaves];counts=leaf.sum(0,dtype=np.int64)
    sums=np.zeros((S.leaves,S.p));xx=np.zeros((S.p,S.p));total=np.zeros(S.p)
    for i in range(0,len(x),block):
        z=x[i:i+block];sums+=leaf[i:i+block].astype(float).T@z;xx+=z.T@z;total+=z.sum(0)
    return LocalStats(counts,sums,len(x),total,xx).freeze()

def combine(a,b):
    return LocalStats(a.count+b.count,a.raw_sum+b.raw_sum,a.n+b.n,a.total+b.total,a.xx+b.xx).freeze()

def event_add(st,x,y):
    # Local source contribution: only observed leaf rows plus shared moments.
    ids=np.flatnonzero(y[:S.leaves])
    if len(ids)!=FACETS:raise ValueError("typed observation must have one leaf per facet")
    co=st.count.copy();su=st.raw_sum.copy();co[ids]+=1;su[ids]+=x
    return LocalStats(co,su,st.n+1,st.total+x,st.xx+np.outer(x,x)).freeze(),ids

def cov(st):
    mu=st.total/st.n;return st.xx/st.n-np.outer(mu,mu)

def pca(c,k):
    e,v=np.linalg.eigh(c);order=np.argsort(-e,kind="stable")[:k]
    return canonical_q(v[:,order])

@dataclass(frozen=True)
class SensorBank:
    a:np.ndarray
    split:int
    @property
    def ids(self):return tuple((0,j)for j in range(self.split))+tuple((1,j)for j in range(self.a.shape[1]-self.split))
    def __post_init__(self):
        if not np.allclose(self.a.T@self.a,np.eye(self.a.shape[1]),atol=2e-8):raise ValueError("sensor axes")
        t=self.a.copy();t.flags.writeable=False;object.__setattr__(self,"a",t)
    def encode(self,x):
        p=x@np.ascontiguousarray(self.a[:,:self.split])
        return p if self.split==self.a.shape[1] else np.concatenate((p,x@np.ascontiguousarray(self.a[:,self.split:])),axis=1)

def grow_sensor(old,new):
    a=pca(cov(old),KOLD);c=cov(new);r=np.eye(S.p)-a@a.T
    z=pca(r@c@r,KNEW);z-=a@(a.T@z);newa=canonical_q(z)
    return SensorBank(a,KOLD),SensorBank(np.column_stack((a,newa)),KOLD)

@dataclass(frozen=True)
class PrototypeModel:
    bank:SensorBank
    indices:np.ndarray
    weights:np.ndarray
    offset:np.ndarray
    center:np.ndarray
    seen:np.ndarray
    counts:np.ndarray
    coarse:np.ndarray
    @property
    def bytes(self):return sum(x.nbytes for x in (self.bank.a,self.indices,self.weights,self.offset,self.center,self.seen,self.counts,self.coarse))
    def predict(self,x):
        z=self.bank.encode(x);zc=z-self.center
        out=np.zeros((len(x),S.labels))
        # Bounded per-facet local reconstruction work; no full dense leaf
        # coefficient matrix retained, not a sparse hardware speed claim.
        for ids in groups()[:-1]:
            w=np.zeros((len(ids),z.shape[1]))
            np.put_along_axis(w,self.indices[ids],self.weights[ids],axis=1)
            out[:,ids]=zc@w.T+self.offset[ids]
        out[:,S.leaves:]=design(z)@self.coarse
        return out

def fit_prototype(bank,st,affine_stats):
    a=bank.a;k=a.shape[1];center=st.total@a/st.n
    zz=a.T@st.xx@a
    means=(st.raw_sum@a)/np.maximum(st.count[:,None],1)
    idx=np.zeros((S.leaves,KEEP),dtype=np.int32);wout=np.zeros((S.leaves,KEEP));offset=np.zeros(S.leaves)
    for ids in groups()[:-1]:
        weights=st.count[ids]
        source=means[ids]
        pooled=(zz-(source.T*weights)@source)/st.n
        pooled=(pooled+pooled.T)*.5
        shrink=.10*float(np.trace(pooled))/k+.005
        pooled.flat[::k+1]+=shrink
        mu=(source-center)*(weights/(weights+2))[:,None]
        raw=np.linalg.solve(pooled,mu.T).T
        seen=weights>0;raw[~seen]=0.
        chosen=np.argsort(-np.abs(raw),axis=1,kind="stable")[:,:KEEP]
        v=np.take_along_axis(raw,chosen,axis=1)
        idx[ids]=chosen;wout[ids]=v
        offset[ids]=-.5*(np.take_along_axis(mu,chosen,axis=1)*v).sum(1)
    # Direct coarse scores in actual sensor coordinates, trained on same labels.
    aug=np.zeros((S.p+1,k+1));aug[:S.p,:k]=a;aug[-1,-1]=1.
    g=reggram(affine_stats);c=affine_stats[1][:,S.leaves:]
    coarse=np.linalg.solve(aug.T@g@aug,aug.T@c)
    model=PrototypeModel(bank,idx,wout,offset,center,st.count>0,st.count.copy(),coarse)
    if model.bytes>MEMORY_BUDGET:raise AssertionError("numeric prototype payload")
    return model

def per_group_threshold(scores,y,seen):
    out=np.zeros(S.labels)
    for ids in calibration_groups():
        valid=ids if ids[0]>=S.leaves else ids[seen[ids]]
        if not len(valid):
            out[ids]=np.inf;continue
        flat=scores[:,valid].reshape(-1)
        ts=np.quantile(flat,[.5,.75,.85,.9,.93,.95,.97,.98,.99,.995,.999])
        t=max(ts,key=lambda t:(f1(scores[:,valid]>=t,y[:,valid])["micro"],t))
        out[ids]=t
    return out

def rankings(scores,y,seen):
    n=len(scores);winner=np.zeros((n,FACETS),dtype=int);gap=np.zeros((n,FACETS));truth=np.zeros((n,FACETS),dtype=int)
    for j,ids in enumerate(groups()[:-1]):
        active=ids[seen[ids]]
        if len(active)<2:raise ValueError("insufficient registered prototype candidates")
        v=scores[:,active]
        order=np.argsort(-v,axis=1,kind="stable")[:,:2]
        winner[:,j]=active[order[:,0]]
        gap[:,j]=v[np.arange(n),order[:,0]]-v[np.arange(n),order[:,1]]
        truth[:,j]=ids[y[:,ids].argmax(1)]
    return winner,gap,truth

def calibrate_refusal(scores,y,seen):
    win,gap,truth=rankings(scores,y,seen);known=seen[truth]
    cut=[]
    for i in range(FACETS):
        cand=np.r_[0.,np.quantile(gap[:,i],[.05,.10,.25,.5,.75,.90,.95,1.]),np.nextafter(gap[:,i].max(),np.inf)]
        def objective(t):
            accepted=gap[:,i]>=t
            k=known[:,i];u=~k
            a=float(((win[:,i]==truth[:,i])&accepted&k).sum()/max(1,k.sum()))
            b=float((~accepted&u).sum()/max(1,u.sum()))
            return ((a+b)/2,a,-t)
        cut.append(float(max(cand,key=objective)))
    return np.array(cut)

def ranked_eval(scores,y,seen,cut,rare_ids,new_ids):
    win,gap,truth=rankings(scores,y,seen);known=seen[truth];accepted=gap>=cut;right=win==truth
    def meas(mask):
        n=int(mask.sum());a=accepted&mask
        return {"count":n,"top1":float((right&mask).sum()/max(1,n)),"accepted_fraction":float(a.sum()/max(1,n)),
                "correct_accepted":float((right&a).sum()/max(1,n)),"accepted_accuracy":float((right&a).sum()/max(1,a.sum()))}
    unknown=~known
    pred=np.zeros_like(y,dtype=bool)
    for j in range(FACETS):
        ii=np.flatnonzero(accepted[:,j]);pred[ii,win[ii,j]]=True
    return {"known":meas(known),"rare":meas(np.isin(truth,rare_ids)),"new":meas(np.isin(truth,new_ids)),
            "unknown_count":int(unknown.sum()),"unknown_refused":float((~accepted&unknown).sum()/max(1,unknown.sum())),
            "known_false_refusal":float((~accepted&known).sum()/max(1,known.sum()))},pred

def eval_model(name,model,rows,seen,edges,rare_ids,new_ids):
    vx=np.concatenate((rows["old_val"][0],rows["new_val"][0],rows["unknown_val"][0]))
    vy=np.concatenate((rows["old_val"][1],rows["new_val"][1],rows["unknown_val"][1]))
    vs=model.predict(vx);cut=calibrate_refusal(vs,vy,seen);ts=per_group_threshold(vs,vy,seen)
    results={}
    for k in ("old_test","old_shift","new_test","high_order","rare_test","unknown_test"):
        x,y,_=rows[k];model.predict(x);elapsed=[]
        for _ in range(3):t0=time.perf_counter();scores=model.predict(x);elapsed.append(time.perf_counter()-t0)
        rank,pred=ranked_eval(scores,y,seen,cut,rare_ids,new_ids)
        independent=scores>=ts;independent[:,:S.leaves]&=seen[None,:]
        routed=close(pred,edges)
        direct=independent[:,S.leaves:]
        results[k]={"rank":rank,"independent_leaf":f1(independent[:,:S.leaves],y[:,:S.leaves]),
            "routed_parent":f1(routed[:,S.leaves:],y[:,S.leaves:]),"direct_parent":f1(direct,y[:,S.leaves:]),
            "median_predict_ms":float(np.median(elapsed))*1e3,"rows":len(x)}
    return {"name":name,"payload_bytes":model.bytes,"refusal_margin":cut.tolist(),
            "group_thresholds":[float(ts[i[0]])for i in calibration_groups()],"eval":results}

def run(seed,mode,imbalance,phase):
    rows=make_world(seed,mode,imbalance,phase)
    xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
    old_counts=yt.sum(0);counts=old_counts+ya.sum(0);seen=counts[:S.leaves]>0
    rare_ids=np.array([i for i in range(S.leaves)if i%S.levels in RARE])
    new_ids=np.array([i for i in range(S.leaves)if OLD<=i%S.levels<KNOWN])
    if not np.all(counts[rare_ids]==4) or np.any(counts[:S.leaves][np.array([i%S.levels>=KNOWN for i in range(S.leaves)])]):
        raise AssertionError("prospective fewshot/unknown support")
    t0=time.perf_counter();old_aff=build_stats((xt,yt));aff=add_stats(old_aff,build_stats((xa,ya)));aff_ms=(time.perf_counter()-t0)*1e3
    g=reggram(aff);c=aff[1]
    t0=time.perf_counter();dense=Model(None,np.linalg.solve(g,c));dense_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();common,_=balanced_initial(old_aff,old_counts,64);_,mixed,_=make_mixed(old_aff,aff,old_counts,counts,common.axes,groups());mixed_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();old=local_stats(xt,yt);new=local_stats(xa,ya);combined=combine(old,new)
    oldb,bank=grow_sensor(old,new);prototype=fit_prototype(bank,combined,aff);proto_ms=(time.perf_counter()-t0)*1e3
    check_x=rows["old_test"][0];prefix=np.array_equal(oldb.encode(check_x),bank.encode(check_x)[:,:KOLD])
    # Actual source observation local update proof. Start from immutable OLD,
    # append a single real new train event and independently replay first row.
    staged,ids=event_add(old,xa[0],ya[0])
    oracle=combine(old,local_stats(xa[:1],ya[:1]))
    unchanged=np.ones(S.leaves,dtype=bool);unchanged[ids]=False
    local_receipt={"touched_leaf_rows":len(ids),"untouched_counts_exact":bool(np.array_equal(staged.count[unchanged],old.count[unchanged])),
        "untouched_sums_exact":bool(np.array_equal(staged.raw_sum[unchanged],old.raw_sum[unchanged])),
        "replay_sum_max":float(np.max(np.abs(staged.raw_sum-oracle.raw_sum))),"replay_cov_max":float(np.max(np.abs(staged.xx-oracle.xx))),
        "old_frozen":not old.raw_sum.flags.writeable,"old_axis_prefix_exact":bool(prefix),
        "old_axis_bytes_exact":bool(np.array_equal(oldb.a,bank.a[:,:KOLD])),
        "old_ids_exact":oldb.ids==bank.ids[:KOLD]}
    edges,er=evidence_edges(yt,ya,[rows[k][1] for k in ("witness_a","witness_b")])
    out=[]
    for name,m,ms in (("dense",dense,dense_ms),("mixed",mixed,mixed_ms),("prototype",prototype,proto_ms)):
        r=eval_model(name,m,rows,seen,edges,rare_ids,new_ids);r["fit_ms"]=ms;out.append(r);guard()
    return {"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"rare_support_min":int(counts[rare_ids].min()),
            "rare_support_max":int(counts[rare_ids].max()),"seen_leaf_count":int(seen.sum()),"unknown_test_distinct":len(set(np.flatnonzero(rows["unknown_test"][1][:,:S.leaves].any(0)))-set(np.flatnonzero(seen))),
            "local_receipt":local_receipt,"hierarchy":er,"models":out,"common_affine_stats_ms":aff_ms,
            "affine_stats_bytes":aff[0].nbytes+aff[1].nbytes,"local_stats_bytes":old.bytes+new.bytes,
            "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();r=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    out=run(seed,mode,imbalance,phase);r.append(out);print(phase,imbalance,mode,seed,"done",out["peakRSS_KiB"],flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA6","rows":r,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
