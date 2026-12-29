"""Wave A3: supervised covariance-metric semantic axes and context-qualified containment."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/"wave_a2")]
from experiment import (P,LEAVES,LABELS,EPS,RIDGE,AxisBank,Stats,learn_dictionary,design,
                        threshold,learned_edges,close_membership,f1,metrics,fit_linear,unit_rows)
from experiment_a2 import (make_world,confirmed_edges,fit_sparse,fit_local,adaptive_append,LocalModel,Dense)
SEEDS=(191,193,197)
MODES=("additive","entangled")
WORLDS=("balanced","confounded")
OLD_RANK=12
NEW_RANK=12
ENERGY=.98
CONTEXTS=4
MIN_SUPPORT=4


def reg_gram(stats):
    g=stats.gram.copy();g.flat[::len(g)+1]+=RIDGE;g[-1,-1]+=.001-RIDGE
    return g


def inv_sqrt(g):
    e,v=np.linalg.eigh(g)
    if np.min(e)<=0 or not np.isfinite(e).all():raise ValueError("positive definite covariance required")
    return (v/np.sqrt(e)[None,:])@v.T


def sqrt(g):
    e,v=np.linalg.eigh(g)
    if np.min(e)<=0 or not np.isfinite(e).all():raise ValueError("positive definite covariance required")
    return (v*np.sqrt(e)[None,:])@v.T


def canonical_q(raw):
    q,r=np.linalg.qr(raw,mode="reduced")
    if len(r) and np.min(np.abs(np.diag(r)))<1e-10:raise ValueError("degenerate proposed axes")
    for j in range(q.shape[1]):
        k=int(np.abs(q[:,j]).argmax())
        if q[k,j]<0:q[:,j]*=-1
    return q


def rank_budget(s,cap):
    energy=s*s;total=float(energy.sum())
    if total<=EPS:return 0,1.
    n=int(np.searchsorted(np.cumsum(energy),ENERGY*total)+1)
    n=min(n,cap,int((s>1e-10).sum()))
    return n,float(energy[:n].sum()/total)


@dataclass(frozen=True)
class SemanticBank:
    axes:np.ndarray
    ids:tuple
    def __post_init__(self):
        if self.axes.ndim!=2 or len(self.axes)!=P+1 or self.axes.shape[1]!=len(self.ids) or len(set(self.ids))!=len(self.ids):
            raise ValueError("semantic axes")
        if not np.isfinite(self.axes).all() or not np.allclose(self.axes.T@self.axes,np.eye(len(self.ids)),atol=2e-10):
            raise ValueError("nonorthogonal axes")
        a=self.axes.copy();a.flags.writeable=False;object.__setattr__(self,"axes",a)
    def encode(self,x):
        # Split columns into stable stage blocks to prevent BLAS kernel shape
        # from altering prefix arithmetic when appended columns grow.
        z=design(x);parts=[]
        stages=tuple(dict.fromkeys(i[0] for i in self.ids))
        for st in stages:
            col=[i for i,k in enumerate(self.ids)if k[0]==st]
            parts.append(z@self.axes[:,col])
        return np.concatenate(parts,axis=1)


@dataclass(frozen=True)
class SemanticModel:
    bank:SemanticBank
    head:np.ndarray
    @property
    def bytes(self):return self.bank.axes.nbytes+self.head.nbytes
    def predict(self,x):return self.bank.encode(x)@self.head


def project_head(bank,g,c):
    a=bank.axes
    return np.linalg.solve(a.T@g@a,a.T@c)


def initial_bank(stats,cap,stage=0,forced=None):
    g=reg_gram(stats);q=inv_sqrt(g)
    u,s,_=np.linalg.svd(q@stats.cross,full_matrices=False)
    k,captured=rank_budget(s,cap)
    if forced is not None:k=min(forced,int((s>1e-10).sum()));captured=float((s[:k]**2).sum()/max(EPS,(s*s).sum()))
    if not k:raise ValueError("no supervised axes")
    axes=canonical_q(q@u[:,:k])
    return SemanticBank(axes,tuple((stage,j)for j in range(k))),captured


def grow_bank(bank,stats,cap):
    g=reg_gram(stats);c=stats.cross
    full=np.linalg.solve(g,c);a=bank.axes
    proj=a@project_head(bank,g,c)
    residual=full-proj
    white=sqrt(g)@residual;u,s,_=np.linalg.svd(white,full_matrices=False)
    k,captured=rank_budget(s,cap)
    total=float(np.linalg.norm(sqrt(g)@full)**2)
    fraction=float(np.linalg.norm(white)**2/max(EPS,total))
    if not k:return bank,{"appended":0,"captured_residual":1.,"old_unexplained_energy":fraction}
    raw=inv_sqrt(g)@u[:,:k];raw-=a@(a.T@raw)
    new=canonical_q(raw)
    # Ordinary Euclidean projection leaves prior span exactly unchanged.
    grown=SemanticBank(np.column_stack((a,new)),bank.ids+tuple((1,j)for j in range(k)))
    return grown,{"appended":k,"captured_residual":captured,"old_unexplained_energy":fraction}


def protected_head(bank,old_model,g,c,anchors,old_labels):
    a=bank.axes;k=a.shape[1];oldk=len(old_model.bank.ids)
    base=np.zeros((k,c.shape[1]));base[:oldk]=old_model.head
    h=bank.encode(anchors)
    _,s,v=np.linalg.svd(h,full_matrices=True)
    rank=int((s>(s[0]*max(h.shape)*np.finfo(float).eps if len(s) else EPS)).sum())
    n=v[rank:].T
    ga=a.T@g@a;ca=a.T@c
    best=np.linalg.solve(ga,ca)
    if n.shape[1]:
        best[:,old_labels]=base[:,old_labels]+n@np.linalg.solve(n.T@ga@n,n.T@(ca-ga@base)[:,old_labels])
    else:best[:,old_labels]=base[:,old_labels]
    return best,{"anchor_rank":rank,"nullity":n.shape[1],"protected_labels":int(old_labels.sum()),
        "protected_anchor_max":float(np.max(np.abs((h@(best-base))[:,old_labels])))}


def context_fit(x,seed,k=CONTEXTS):
    z=unit_rows(x);rng=np.random.default_rng(seed)
    centers=z[rng.choice(len(z),k,replace=False)].copy()
    for _ in range(20):
        assignment=(z@centers.T).argmax(1)
        for i in range(k):
            mask=assignment==i
            if mask.any():centers[i]=unit_rows(z[mask].mean(0,keepdims=True))[0]
    return centers


def context_assign(x,centers):
    affinity=unit_rows(x)@centers.T
    order=np.argsort(-affinity,axis=1,kind="stable")
    ids=order[:,0];gap=np.take_along_axis(affinity,order[:,:1],axis=1)[:,0]-np.take_along_axis(affinity,order[:,1:2],axis=1)[:,0]
    return ids,gap


def context_edges(train_x,train_y,witness,centers,cut):
    train_ids,gap=context_assign(train_x,centers)
    accepted={}
    for k in range(len(centers)):
        local_train=train_y[(train_ids==k)&(gap>=cut)]
        if len(local_train)<MIN_SUPPORT:accepted[k]=();continue
        groups=[]
        for x,y,ids in witness:
            ki,kg=context_assign(x,centers);m=(ki==k)&(kg>=cut)
            groups.append((ids[m],y[m]))
        e,_=confirmed_edges(local_train,groups,min_support=MIN_SUPPORT)
        accepted[k]=e
    return accepted


def context_close(pred,x,global_edges,local_edges,centers,cut):
    base=close_membership(pred,global_edges);out=base.copy()
    ids,gap=context_assign(x,centers)
    for k,edges in local_edges.items():
        mask=(ids==k)&(gap>=cut)
        if mask.any():out[mask]=close_membership(base[mask],tuple(global_edges)+tuple(edges))
    return base,out,gap>=cut


def drift(x,seed):
    rng=np.random.default_rng(seed)
    gain=np.exp(rng.normal(0,.32,size=x.shape[1]))
    perm=rng.permutation(x.shape[1]);offset=rng.uniform(0,.035,size=x.shape[1])
    return np.maximum(.83*x*gain+.17*x[:,perm]+offset,0)


def margin(scores,t):
    return np.min(np.abs(scores[:,:LEAVES]-t),axis=1)


def selective(scores,y,t,cut):
    mask=margin(scores,t)>=cut;pred=scores>=t
    return {"coverage":float(mask.mean()),"selected":int(mask.sum()),
            "leaf_micro":f1(pred[mask,:LEAVES],y[mask,:LEAVES])["micro"] if mask.any()else None,
            "full_exact":float((pred[mask]==y[mask]).all(1).mean()) if mask.any()else None}


def eval_model(name,model,splits,t,select_cut,global_edges,local_edges,centers,ctx_cut):
    out={}
    for k,(x,y) in splits.items():
        t0=time.perf_counter();scores=model.predict(x);elapsed=time.perf_counter()-t0
        pred=scores>=t;cl,ctx,covered=context_close(pred,x,global_edges,local_edges,centers,ctx_cut)
        truth=y.astype(bool);added=ctx&~cl
        out[k]=metrics(scores,y,t,global_edges)|{"predict_ms":elapsed*1e3,"rows":len(x),
            "context":f1(ctx,y),"context_coverage":float(covered.mean()),
            "context_correct_additions":int((added&truth).sum()),"context_false_additions":int((added&~truth).sum()),
            "selective":selective(scores,y,t,select_cut)}
    return {"name":name,"threshold":t,"select_margin":select_cut,"model_bytes_lower_bound":model.bytes,"eval":out}


def run(seed,mode,world):
    ds,oracle=make_world(seed,mode,world)
    xt,yt,*_=ds["old_train"];xa,ya,*_=ds["new_train"]
    xv,yv,*_=ds["old_val"];xav,yav,*_=ds["new_val"]
    xall=np.concatenate((xt,xa));yall=np.concatenate((yt,ya));val=np.concatenate((xv,xav));valy=np.concatenate((yv,yav))
    oldstats=Stats.from_rows(design(xt),yt);added=Stats.from_rows(design(xa),ya)
    stats=Stats(oldstats.gram+added.gram,oldstats.cross+added.cross)
    oldbank,energy=initial_bank(oldstats,OLD_RANK)
    old=SemanticModel(oldbank,project_head(oldbank,reg_gram(oldstats),oldstats.cross))
    grown,growth=grow_bank(oldbank,stats,NEW_RANK);g=reg_gram(stats);c=stats.cross
    reuse=SemanticModel(grown,project_head(grown,g,c))
    refactor,refactor_energy=initial_bank(stats,len(grown.ids),stage=2,forced=len(grown.ids))
    ref=SemanticModel(refactor,project_head(refactor,g,c))
    old_labels=yt.any(0);anchors=xt[::2][:8]
    head,protect=protected_head(grown,old,g,c,anchors,old_labels)
    protected=SemanticModel(grown,head)
    dense=Dense(stats)
    growth.update(old_rank=len(oldbank.ids),total_rank=len(grown.ids),old_energy=energy,refactor_energy=refactor_energy,
        ids_exact=oldbank.ids==grown.ids[:len(oldbank.ids)],axes_exact=bool(np.array_equal(oldbank.axes,grown.axes[:,:len(oldbank.ids)])),
        coordinate_prefix_exact=bool(np.array_equal(oldbank.encode(ds["old_test"][0]),grown.encode(ds["old_test"][0])[:,:len(oldbank.ids)])))
    protect["actual_anchor_abs_error"]=float(np.max(np.abs((protected.predict(anchors)-old.predict(anchors))[:,old_labels])))
    # A1/A2 controls reproduced on same fresh train/validation worlds.
    sparse=AxisBank((learn_dictionary(xt,20,seed+100),),(0.,))
    fixed,_=sparse.append(xa,xv,12,seed+300)
    a1=fit_linear(xall,yall,lambda q:fixed.encode(q)[0],sum(d.nbytes for d in fixed.dictionaries))
    oh=fit_sparse(sparse.encode(xt)[0],yt,6,True)
    localbank,_=adaptive_append(sparse,xa,xav,xv,seed+200)
    a2,_,_=fit_local(localbank or sparse,oh,xa,ya)
    # Existing evidence controls, independent witness labels.
    wg=[(ds[k][3],ds[k][1])for k in ("witness_a","witness_b")]
    global_edges,receipts=confirmed_edges(yall,wg)
    centers=context_fit(xall,seed+900)
    _,vg=context_assign(val,centers);ctx_cut=float(np.quantile(vg,.20))
    local_edges=context_edges(xall,yall,[(ds[k][0],ds[k][1],ds[k][3])for k in ("witness_a","witness_b")],centers,ctx_cut)
    corrupted={"tested":False}
    if global_edges:
        chosen=sorted(global_edges)[0];cb=wg[1][1].copy();count=int((cb[:,chosen[0]]==1).sum())
        cb[cb[:,chosen[0]]==1,chosen[1]]=0.
        alt,_=confirmed_edges(yall,[wg[0],(wg[1][0],cb)])
        corrupted={"tested":True,"edge":chosen,"contrary_events":count,"rejected":chosen not in alt}
    splits={}
    for k in ("old_test","new_test","high_order"):
        x,y,*_=ds[k];splits[k]=(x,y);splits[k+"_shift"]=(drift(x,seed+6000),y)
    out=[]
    oldt=threshold(old.predict(xv),yv)
    for n,m,t in (("dense",dense,threshold(dense.predict(val),valy)),
        ("reuse",reuse,threshold(reuse.predict(val),valy)),("rank_refactor",ref,threshold(ref.predict(val),valy)),
        ("protected",protected,oldt),("A1_sparse_replay",a1,threshold(a1.predict(val),valy)),
        ("A2_local",a2,threshold(LocalModel(sparse,oh).predict(xv),yv))):
        select_cut=float(np.median(np.concatenate((margin(m.predict(val),t),margin(m.predict(drift(val,seed+5000)),t)))))
        out.append(eval_model(n,m,splits,t,select_cut,global_edges,local_edges,centers,ctx_cut))
    false=lambda e:[list(q)for q in e if np.any((oracle[:,q[0]]==1)&(oracle[:,q[1]]==0))]
    return {"seed":seed,"mode":mode,"world":world,"growth":growth,"protection":protect,
        "context":{"global_edges":len(global_edges),"global_false":false(global_edges),"local_edges_by_context":{k:len(v)for k,v in local_edges.items()},
                   "context_cut":ctx_cut,"corrupt_control":corrupted},"models":out}


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();rows=[]
    for world in WORLDS:
        for mode in MODES:
            for seed in SEEDS:
                r=run(seed,mode,world);rows.append(r);print(world,mode,seed,"done",flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA3","rows":rows,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
