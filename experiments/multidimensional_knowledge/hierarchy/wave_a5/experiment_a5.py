"""A5 frequency-conditioned shared/private supervised geometric axes."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,json,math,sys,time,resource
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"wave_a4"))
from experiment_a4 import (TIERS,SEEDS as _OLD,MODES,IMBALANCES,PHASES,RIDGE,ENERGY,EPS,THRESHOLDS,FACETS,
    Bank,Model,build_stats,add_stats,reggram,root_pair,spectral_axes,canonical_q,projected,initial,grow,make_world,
    design,f1,threshold,evidence_edges,close,guard)
SEEDS=(239,241,251)
S=TIERS["large"]
MEMORY_BUDGET=4045648
COMMON=64


def groups(random_seed=None):
    leaves=np.arange(S.leaves)
    if random_seed is not None:leaves=np.random.default_rng(random_seed).permutation(leaves)
    leaf=tuple(leaves[i*S.levels:(i+1)*S.levels].copy()for i in range(FACETS))
    coarse=np.arange(S.leaves,S.labels)
    return leaf+(coarse,)

def calibration_groups():
    return groups()[:-1]+(np.arange(S.leaves,S.leaves+S.parents),np.arange(S.leaves+S.parents,S.labels))

def balanced_weights(g,c,counts):
    q,_=root_pair(g);white=q@c
    raw=np.where(counts>0,1/np.sqrt(np.maximum(counts,4)),0.)
    out=np.zeros_like(raw)
    for ids,target in zip(calibration_groups(),(.70/FACETS,)*FACETS+(.20,.10)):
        energy=float(np.linalg.norm(white[:,ids]*raw[ids])**2)
        if energy>EPS:out[ids]=raw[ids]*math.sqrt(target/energy)
    return out


def balanced_initial(st,counts,cap):
    g=reggram(st);c=st[1];q,_=root_pair(g);w=balanced_weights(g,c,counts)
    u,e=spectral_axes(q@(c*w),cap)
    a=canonical_q(q@u);return Bank(a,a.shape[1]),e


def balanced_grow(bank,st,counts,cap):
    g=reggram(st);c=st[1];q,root=root_pair(g);w=balanced_weights(g,c,counts)
    full=np.linalg.solve(g,c);a=bank.axes;old=a@projected(bank,g,c)
    residual=(full-old)*w
    u,e=spectral_axes(root@residual,cap)
    raw=q@u;raw-=a@(a.T@raw);new=canonical_q(raw)
    return Bank(np.column_stack((a,new)),len(bank.ids)),e


def private_budget(gs):
    common_cost=COMMON*(S.p+1+S.labels)
    per_rank=sum(S.p+1+len(g)for g in gs)
    total=(MEMORY_BUDGET//8-common_cost)//per_rank
    old=total*170//298
    return old,total-old,total


def private_residual_basis(existing,g,c,q,root,w,cap):
    full=np.linalg.solve(g,c)
    base=np.linalg.solve(existing.T@g@existing,existing.T@c)
    residual=(full-existing@base)*w
    white=root@residual
    u,s,_=np.linalg.svd(white,full_matrices=False)
    rank=min(cap,int((s>1e-10).sum()),g.shape[0]-existing.shape[1])
    if rank<=0:return np.empty((len(existing),0))
    raw=q@u[:,:rank];raw-=existing@(existing.T@raw)
    return canonical_q(raw)


@dataclass(frozen=True)
class PrivateBank:
    common:np.ndarray
    private:tuple
    splits:tuple
    groups:tuple
    def __post_init__(self):
        if not len(self.private)==len(self.groups)==len(self.splits):raise ValueError("group inventory")
        if sorted(np.concatenate(self.groups).tolist())!=list(range(S.labels)):raise ValueError("label partition")
        vectors=[]
        for a,k in zip(self.private,self.splits):
            if not 0<=k<=a.shape[1]:raise ValueError("old private split")
            merged=np.column_stack((self.common,a))
            if not np.allclose(merged.T@merged,np.eye(merged.shape[1]),atol=2e-8):raise ValueError("private axes orthogonality")
            z=a.copy();z.flags.writeable=False;vectors.append(z)
        com=self.common.copy();com.flags.writeable=False
        object.__setattr__(self,"common",com);object.__setattr__(self,"private",tuple(vectors))
        group_copies=[]
        for ids in self.groups:
            copy=ids.copy();copy.flags.writeable=False;group_copies.append(copy)
        object.__setattr__(self,"groups",tuple(group_copies))
    def common_code(self,x):return design(x)@np.ascontiguousarray(self.common)
    def group_code(self,x,i,shared=None):
        z=design(x);shared=self.common_code(x)if shared is None else shared
        a=self.private[i];k=self.splits[i]
        p=z@np.ascontiguousarray(a[:,:k])
        if k<a.shape[1]:p=np.concatenate((p,z@np.ascontiguousarray(a[:,k:])),axis=1)
        return np.concatenate((shared,p),axis=1)
    def merged(self,i):return np.column_stack((self.common,self.private[i]))
    @property
    def ids(self):return tuple((0,j)for j in range(self.common.shape[1])),tuple(tuple((i,0,j)for j in range(k))+tuple((i,1,j)for j in range(a.shape[1]-k))for i,(a,k)in enumerate(zip(self.private,self.splits)))


@dataclass(frozen=True)
class PrivateModel:
    bank:PrivateBank
    heads:tuple
    @property
    def bytes(self):return self.bank.common.nbytes+sum(a.nbytes for a in self.bank.private)+sum(h.nbytes for h in self.heads)
    def predict(self,x):
        shared=self.bank.common_code(x);out=np.empty((len(x),S.labels))
        for i,ids in enumerate(self.bank.groups):out[:,ids]=self.bank.group_code(x,i,shared)@self.heads[i]
        return out


def fit_heads(bank,g,c):
    out=[]
    for i,ids in enumerate(bank.groups):
        a=bank.merged(i);out.append(np.linalg.solve(a.T@g@a,a.T@c[:,ids]))
    return tuple(out)


def make_mixed(oldstats,stats,old_counts,counts,common,gs):
    cap_old,cap_new,total=private_budget(gs)
    gold=reggram(oldstats);cold=oldstats[1];qold,rold=root_pair(gold);wo=balanced_weights(gold,cold,old_counts)
    g=reggram(stats);c=stats[1];q,r=root_pair(g);w=balanced_weights(g,c,counts)
    oldparts=[];parts=[]
    for ids in gs:
        oldp=private_residual_basis(common,gold,cold[:,ids],qold,rold,wo[ids],cap_old)
        merged=np.column_stack((common,oldp))
        newp=private_residual_basis(merged,g,c[:,ids],q,r,w[ids],cap_new)
        oldparts.append(oldp);parts.append(np.column_stack((oldp,newp)))
    split=tuple(p.shape[1]for p in oldparts)
    oldbank=PrivateBank(common,tuple(oldparts),split,gs)
    grown=PrivateBank(common,tuple(parts),split,gs)
    old=PrivateModel(oldbank,fit_heads(oldbank,gold,cold))
    model=PrivateModel(grown,fit_heads(grown,g,c))
    if model.bytes>MEMORY_BUDGET:raise AssertionError("numeric budget")
    return old,model,{"common_axes":len(common.T),"private_old":list(split),
                     "private_total":[p.shape[1]for p in parts],"budget_old":cap_old,"budget_new":cap_new}


def protected_mixed(old,model,g,c,anchors,labels):
    heads=[];max_error=0.;nullities=[]
    for i,ids in enumerate(model.bank.groups):
        bank=model.bank;a=bank.merged(i);ga=a.T@g@a;ca=a.T@c[:,ids]
        h=bank.group_code(anchors,i)
        _,s,v=np.linalg.svd(h,full_matrices=True);rank=int((s>s[0]*max(h.shape)*np.finfo(float).eps).sum());n=v[rank:].T
        prior=np.zeros((len(a.T),len(ids)));prior[:old.heads[i].shape[0]]=old.heads[i]
        m=np.linalg.solve(ga,ca);protect=labels[ids]
        if protect.any():
            if n.shape[1]:m[:,protect]=prior[:,protect]+n@np.linalg.solve(n.T@ga@n,n.T@(ca-ga@prior)[:,protect])
            else:m[:,protect]=prior[:,protect]
            max_error=max(max_error,float(np.max(np.abs((h@(m-prior))[:,protect]))))
        heads.append(m);nullities.append(n.shape[1])
    result=PrivateModel(model.bank,tuple(heads))
    actual=float(np.max(np.abs((result.predict(anchors)-old.predict(anchors))[:,labels])))
    return result,{"nullities":nullities,"linear_error":max_error,"actual_anchor_error":actual}


def threshold_groups(scores,y):
    t=np.zeros(S.labels)
    for ids in calibration_groups():t[ids]=threshold(scores[:,ids],y[:,ids])
    return t


def model_eval(model,rows,t,global_t,edges,rare,newleaf):
    out={}
    for name in ("old_test","old_shift","new_test","high_order"):
        x,y,_=rows[name];model.predict(x);times=[]
        for _ in range(3):start=time.perf_counter();scores=model.predict(x);times.append(time.perf_counter()-start)
        pred=scores>=t;pg=scores>=global_t;cl=close(pred,edges);add=cl&~pred
        facets=[f1(pred[:,ids],y[:,ids])for ids in groups()[:-1]]
        out[name]={"leaf":f1(pred[:,:S.leaves],y[:,:S.leaves]),
            "parent":f1(pred[:,S.leaves:S.leaves+S.parents],y[:,S.leaves:S.leaves+S.parents]),
            "grand":f1(pred[:,-S.grand:],y[:,-S.grand:]),"full":f1(pred,y),
            "global_leaf":f1(pg[:,:S.leaves],y[:,:S.leaves]),"closed":f1(cl,y),
            "min_facet_macro":min(q["macro"]for q in facets),"facets":facets,
            "rare_leaf":f1(pred[:,rare],y[:,rare]),"novel_leaf":f1(pred[:,newleaf],y[:,newleaf]),
            "truth_rare_positive":int(y[:,rare].sum()),"truth_novel_positive":int(y[:,newleaf].sum()),
            "closure_false_additions":int((add&~y).sum()),"closure_true_additions":int((add&y).sum()),
            "median_predict_ms":float(np.median(times))*1e3,"rows":len(x)}
    return out


def run(seed,mode,imbalance,phase):
    rows=make_world(S,seed,mode,imbalance,phase);xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
    xv,yv,_=rows["old_val"];xav,yav,_=rows["new_val"]
    t0=time.perf_counter();oldst=build_stats((xt,yt));stats=add_stats(oldst,build_stats((xa,ya)));common_ms=(time.perf_counter()-t0)*1e3
    g=reggram(stats);c=stats[1];counts=yt.sum(0)+ya.sum(0);old_counts=yt.sum(0)
    t0=time.perf_counter();dense=Model(None,np.linalg.solve(g,c));dense_ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();oldbank,_=initial(oldst,170);a4,_=grow(oldbank,stats,128);a4model=Model(a4,projected(a4,g,c));a4ms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();b0,_=balanced_initial(oldst,old_counts,170);bg,_=balanced_grow(b0,stats,counts,128);balanced=Model(bg,projected(bg,g,c));bms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();common_bank,_=balanced_initial(oldst,old_counts,COMMON)
    if common_bank.axes.shape[1]!=COMMON:raise RuntimeError("common rank smaller than fixed comparison budget")
    old,mixed,info=make_mixed(oldst,stats,old_counts,counts,common_bank.axes,groups());mms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();_,random,rinfo=make_mixed(oldst,stats,old_counts,counts,common_bank.axes,groups(seed+7000));rms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();protected,pr=protected_mixed(old,mixed,g,c,xt[:8],old_counts>0);pms=(time.perf_counter()-t0)*1e3
    # Stable original common+private coordinate prefix checked on actual old test.
    xold=rows["old_test"][0];info.update(common_bytes_exact=np.array_equal(old.bank.common,mixed.bank.common),
        private_bytes_exact=all(np.array_equal(a,b[:,:a.shape[1]])for a,b in zip(old.bank.private,mixed.bank.private)),
        per_group_coordinate_exact=all(np.array_equal(old.bank.group_code(xold,i),mixed.bank.group_code(xold,i)[:,:COMMON+old.bank.private[i].shape[1]])for i in range(len(old.bank.groups))),
        ids_exact=old.bank.ids[0]==mixed.bank.ids[0] and all(a==b[:len(a)]for a,b in zip(old.bank.ids[1],mixed.bank.ids[1])))
    guard();edges,er=evidence_edges(yt,ya,[rows[k][1]for k in ("witness_a","witness_b")])
    leaf_counts=counts[:S.leaves];positive=leaf_counts>0
    q=float(np.quantile(leaf_counts[positive],.25));rare=np.flatnonzero(positive&(leaf_counts<=q))
    newleaf=np.array([i for i in range(S.leaves)if i%S.levels>=S.old_levels])
    vy=np.concatenate((yv,yav));out=[]
    for n,m,ms in (("dense",dense,dense_ms),("A4_unweighted",a4model,a4ms),("balanced_shared",balanced,bms),
                   ("mixed_facet",mixed,mms),("mixed_random",random,rms),("mixed_protected",protected,pms)):
        if n!="dense" and m.bytes>MEMORY_BUDGET:raise RuntimeError("numeric inference payload exceeds comparison cap")
        vs=np.concatenate((m.predict(xv),m.predict(xav)));t=threshold_groups(vs,vy);global_t=threshold(vs,vy)
        out.append({"name":n,"thresholds":[float(t[i[0]])for i in calibration_groups()],
                    "global_threshold":global_t,"inference_payload_bytes":m.bytes,"fit_ms_excluding_common_stats":ms,
                    "eval":model_eval(m,rows,t,global_t,edges,rare,newleaf)})
        guard()
    return {"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"common_stats_ms":common_ms,
           "update_stats_bytes":stats[0].nbytes+stats[1].nbytes,"growth":info,"random_growth":rinfo,"protection":pr,
           "rare_count":len(rare),"rare_threshold_train_count":q,"models":out,"hierarchy":er,
           "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();rows=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    r=run(seed,mode,imbalance,phase);rows.append(r);print(phase,imbalance,mode,seed,"done",r["peakRSS_KiB"],flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA5","rows":rows,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
