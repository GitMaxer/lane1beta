"""Wave A1: train-only sparse geometric multi-label membership, NumPy CPU."""
from __future__ import annotations
from dataclasses import dataclass
import argparse, itertools, json, math, time
from pathlib import Path
import numpy as np

P=96
FACETS=4
LEVELS=6
OLD_LEVELS=4
LEAVES=24
PARENTS=12
GRAND=4
LABELS=40
K0=20
K1=12
SPARSITY=6
RIDGE=.1
SEEDS=(71,97,131)
EPS=1e-10
FIXED_THRESHOLDS=(.25,.35,.45,.5,.55,.65,.75)
MODES=("additive","entangled")


def finite(x,shape=None):
    if not isinstance(x,np.ndarray) or x.dtype!=np.float64 or (shape is not None and x.shape!=shape) or not np.isfinite(x).all():
        raise ValueError("invalid bounded finite float64 matrix")
    return x


def unit_rows(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(EPS)


def normalized_dict(d):
    return unit_rows(np.maximum(d,EPS))


def sparse_code(x,d,*,steps=18,k=SPARSITY):
    """Fixed projected nonnegative gradient, then deterministic top-k support.

    Dense working arithmetic is intentional; sparse representation is not a
    claim of sparse hardware execution. Fixed support projection each step.
    """
    finite(x);finite(d)
    if x.ndim!=2 or d.ndim!=2 or x.shape[1]!=d.shape[1] or len(x)>8192 or len(d)>128 or np.min(x)<0:
        raise ValueError("geometry or bound")
    gram=d@d.T
    z=x@d.T
    a=np.zeros_like(z)
    step=1./max(float(np.max(gram.sum(axis=1))),EPS)
    for _ in range(steps):
        a=np.maximum(a+step*(z-a@gram),0)
        if k<len(d):
            order=np.argsort(-a,axis=1,kind="stable")
            keep=order[:,:k]
            out=np.zeros_like(a);np.put_along_axis(out,keep,np.take_along_axis(a,keep,axis=1),axis=1);a=out
    return a


def learn_dictionary(x,k,seed,*,iterations=95):
    """Unsupervised train-only NMF. No output labels or graph accepted."""
    finite(x)
    if x.ndim!=2 or not (1<=len(x)<=8192) or not (1<=k<=128) or x.shape[1]>256 or x.min()<0:
        raise ValueError("bounded nonnegative training matrix expected")
    rng=np.random.default_rng(seed)
    d=normalized_dict(rng.random((k,x.shape[1])))
    a=rng.random((len(x),k))+.1
    # Positive L1 coefficient penalty. Row norm constraint transferred into A.
    for _ in range(iterations):
        a*=((x@d.T)/(a@(d@d.T)+.035+EPS)).clip(0,1e4)
        d*=((a.T@x)/((a.T@a)@d+EPS)).clip(0,1e4)
        scale=np.linalg.norm(d,axis=1).clip(EPS)
        d/=scale[:,None];a*=scale[None,:]
    return normalized_dict(d)


@dataclass(frozen=True)
class AxisBank:
    dictionaries: tuple
    # Later dictionary applies only if original residual norm > threshold.
    cutoffs: tuple

    def __post_init__(self):
        if not self.dictionaries or len(self.dictionaries)!=len(self.cutoffs):
            raise ValueError("stage inventory")
        for d,c in zip(self.dictionaries,self.cutoffs):
            finite(d)
            if d.ndim!=2 or d.shape[1]!=P or not 1<=len(d)<=128 or not math.isfinite(c) or c<0:
                raise ValueError("stage geometry")
        object.__setattr__(self,"dictionaries",tuple(_freeze(d) for d in self.dictionaries))

    @property
    def axis_ids(self):
        return tuple((stage,i) for stage,d in enumerate(self.dictionaries) for i in range(len(d)))

    def encode(self,x):
        residual=x.copy();codes=[]
        for d,c in zip(self.dictionaries,self.cutoffs):
            active=np.linalg.norm(residual,axis=1)>c
            a=np.zeros((len(x),len(d)))
            if active.any():
                a[active]=sparse_code(residual[active],d)
            residual=np.maximum(residual-a@d,0.)
            codes.append(a)
        return np.concatenate(codes,axis=1),residual

    def append(self,new,old_validation,k,seed,random=False):
        before,_=self.encode(old_validation)
        _,rnew=self.encode(new)
        _,rold=self.encode(old_validation)
        # Fixed calibration from OLD VALIDATION only; no test or label.
        cutoff=float(np.quantile(np.linalg.norm(rold,axis=1),.98))
        rng=np.random.default_rng(seed)
        d=(normalized_dict(rng.random((k,P))) if random else learn_dictionary(rnew,k,seed))
        out=AxisBank(self.dictionaries+(d,),self.cutoffs+(cutoff,))
        after,_=out.encode(old_validation)
        if not np.array_equal(before,after[:,:before.shape[1]]):
            raise AssertionError("existing axis prefix changed")
        return out,cutoff


def _freeze(x):
    a=x.copy();a.flags.writeable=False;return a


def design(x):
    return np.concatenate((x,np.ones((len(x),1))),axis=1)


@dataclass
class Stats:
    gram:np.ndarray
    cross:np.ndarray

    @classmethod
    def from_rows(cls,z,y):
        finite(z);finite(y)
        return cls(z.T@z,z.T@y)

    def revise(self,z,old,new):
        """One observed row's target correction. Same actual coordinate row."""
        finite(z);finite(old);finite(new)
        if z.ndim!=1 or old.ndim!=1 or old.shape!=new.shape or self.cross.shape!=(len(z),len(old)):
            raise ValueError("revision geometry")
        return Stats(self.gram.copy(),self.cross+np.outer(z,new-old))

    def solve(self):
        eye=np.eye(len(self.gram))*RIDGE
        eye[-1,-1]=.001
        return np.linalg.solve(self.gram+eye,self.cross)


def learned_edges(y):
    """Learn strict-frequency pairwise label containment; transitive closure implicit."""
    n=y.sum(axis=0);co=y.T@y
    edges=[]
    for child in range(y.shape[1]):
        if n[child]<4:continue
        for parent in range(y.shape[1]):
            if n[parent]>n[child] and co[child,parent]==n[child]:
                edges.append((child,parent))
    return tuple(edges)


def close_membership(pred,edges):
    out=pred.copy()
    # DAG edges strictly increase train frequency; repeated fixed-point closure.
    for _ in range(out.shape[1]):
        changed=False
        for child,parent in edges:
            need=out[:,child]&~out[:,parent]
            if need.any():out[need,parent]=True;changed=True
        if not changed:break
    else:raise RuntimeError("closure did not converge")
    return out


def f1(pred,y):
    pred=pred.astype(bool);true=y.astype(bool)
    tp=(pred&true).sum(axis=0);fp=(pred&~true).sum(axis=0);fn=(~pred&true).sum(axis=0)
    per=2*tp/np.maximum(2*tp+fp+fn,1)
    active=true.any(axis=0)
    return dict(micro=float(2*tp.sum()/max(1,2*tp.sum()+fp.sum()+fn.sum())),macro=float(per[active].mean()) if active.any() else 0.,exact=float((pred==true).all(axis=1).mean()))


def metrics(scores,y,t,edges):
    pred=scores>=t
    closed=close_membership(pred,edges)
    truth=y.astype(bool)
    return {"raw":f1(pred,y),"closed":f1(closed,y),
            "leaf":f1(pred[:,:LEAVES],y[:,:LEAVES]),
            "parent":f1(pred[:,LEAVES:LEAVES+PARENTS],y[:,LEAVES:LEAVES+PARENTS]),
            "grand":f1(pred[:,-GRAND:],y[:,-GRAND:]),
            "multi_parent_exact":float((closed[:,LEAVES:] == truth[:,LEAVES:]).all(axis=1).mean()),
            "raw_violation_count":int(sum((pred[:,c]&~pred[:,p]).sum() for c,p in edges))}


def threshold(scores,y):
    return max(FIXED_THRESHOLDS,key=lambda t:(f1(scores>=t,y)["micro"],-abs(t-.5),-t))


def make_world(seed,mode):
    rng=np.random.default_rng(seed)
    # Hidden sensory basis, sparse positive parts. Random assignments are
    # independent of category text/ID. Signed interaction is a negative world.
    d=np.zeros((LEAVES,P))
    for j in range(LEAVES):
        take=rng.choice(P,size=18,replace=False)
        d[j,take]=rng.uniform(.4,1.3,size=len(take))
    d=unit_rows(d)
    mix=rng.normal(size=(LEAVES,P))/np.sqrt(P)
    pair=rng.normal(size=(LEAVES,LEAVES,P))/np.sqrt(P)
    memberships=np.zeros((LEAVES,PARENTS))
    for j in range(LEAVES):
        # Polyhierarchy; two cross-facet parent memberships per item.
        memberships[j,rng.choice(PARENTS,size=2,replace=False)]=1
    pg=np.zeros((PARENTS,GRAND))
    for j in range(PARENTS):
        pg[j,[j%GRAND,(j+1)%GRAND]]=1
    combos=np.array(list(itertools.product(range(LEVELS),repeat=FACETS)),dtype=np.int64)
    old=combos[(combos<OLD_LEVELS).all(axis=1)]
    new=combos[(combos>=OLD_LEVELS).any(axis=1)]
    old=old[rng.permutation(len(old))];new=new[rng.permutation(len(new))]
    # Old heldout combos completely absent train; new train has <=2 new factors,
    # explicit withheld high-order compositions contain 3/4 future factors.
    new_trainable=new[(new>=OLD_LEVELS).sum(axis=1)<=2]
    new_hard=new[(new>=OLD_LEVELS).sum(axis=1)>=3]
    split={"old_train":old[:154],"old_val":old[154:205],"old_test":old[205:],
           "new_train":new_trainable[:360],"new_val":new_trainable[360:440],
           "new_test":new_trainable[440:540],"new_composition":new_hard[:100]}
    def draw(c,rep):
        c=np.repeat(c,rep,axis=0)
        ids=c+np.arange(FACETS)*LEVELS
        one=np.zeros((len(c),LEAVES));np.put_along_axis(one,ids,1.,axis=1)
        if mode=="additive":
            strengths=rng.uniform(.8,1.2,size=(len(c),FACETS))
            x=(d[ids]*strengths[:,:,None]).sum(1)+rng.normal(0,.035,size=(len(c),P))
        else:
            x=mix[ids].sum(1)
            for i,j in itertools.combinations(range(FACETS),2):
                x+=.65*pair[ids[:,i],ids[:,j]]
            x=np.maximum(x+.12+rng.normal(0,.035,size=(len(c),P)),0.)
        x=np.maximum(x,0.)
        par=(one@memberships>0).astype(float);grand=(par@pg>0).astype(float)
        return np.asarray(x,dtype=np.float64),np.concatenate((one,par,grand),axis=1),c
    return {name:draw(c,2 if "train" in name else 1) for name,c in split.items()},memberships,pg


class Linear:
    def __init__(self,coef,encoder,bytes_):
        self.coef=coef;self.encoder=encoder;self.bytes=bytes_+coef.nbytes
    def predict(self,x):return design(self.encoder(x))@self.coef


def fit_linear(x,y,encoder,bytes_=0):
    z=design(encoder(x));return Linear(Stats.from_rows(z,y).solve(),encoder,bytes_)


class Neighbors:
    def __init__(self,x,y,k):
        self.x=unit_rows(x.copy());self.y=y.copy();self.k=k;self.bytes=self.x.nbytes+self.y.nbytes
    def predict(self,x):
        sim=unit_rows(x)@self.x.T
        idx=np.argsort(-sim,axis=1,kind="stable")[:,:self.k]
        if self.k==0:return np.zeros((len(x),self.y.shape[1]))
        return self.y[idx].mean(axis=1)


class ExactLookup:
    def __init__(self,x,y):
        self.rows={q.tobytes():t.copy() for q,t in zip(x,y)}
        self.bytes=sum(len(q)+t.nbytes for q,t in self.rows.items())
    def predict(self,x):return np.stack([self.rows.get(q.tobytes(),np.zeros(LABELS)) for q in x])


def eval_model(name,model,splits,edges,threshold_value):
    start=time.perf_counter();out={}
    for split,(x,y,_) in splits.items():
        t0=time.perf_counter();scores=model.predict(x);elapsed=time.perf_counter()-t0
        out[split]=metrics(scores,y,threshold_value,edges)|{"predict_ms":elapsed*1e3,"rows":len(x)}
    return {"name":name,"threshold":threshold_value,"model_bytes_lower_bound":model.bytes,"eval":out,"all_eval_ms":(time.perf_counter()-start)*1e3}


def run(seed,mode):
    ds,truth_members,truth_pg=make_world(seed,mode)
    xt,yt,_=ds["old_train"];xv,yv,_=ds["old_val"]
    xa,ya,_=ds["new_train"];xav,yav,_=ds["new_val"]
    old_splits={k:ds[k] for k in ("old_test","new_test","new_composition")}
    after_splits=old_splits
    old_edges=learned_edges(yt);full_y=np.concatenate((yt,ya));after_edges=learned_edges(full_y)
    start=time.perf_counter()
    bank=AxisBank((learn_dictionary(xt,K0,seed+100),),(0.,))
    initial_dictionary_ms=(time.perf_counter()-start)*1e3
    random_bank=AxisBank((normalized_dict(np.random.default_rng(seed+200).random((K0,P))),),(0.,))
    xall=np.concatenate((xt,xa));yall=full_y
    valall=np.concatenate((xv,xav));valy=np.concatenate((yv,yav))
    result={"seed":seed,"mode":mode,"initial_dictionary_ms":initial_dictionary_ms,
            "splits":{k:len(v[0]) for k,v in ds.items()},"old":[],"after":[]}
    def axis_model(b,x,y):
        return fit_linear(x,y,lambda v:b.encode(v)[0],sum(d.nbytes for d in b.dictionaries))
    old_models={"sparse":axis_model(bank,xt,yt),"random":axis_model(random_bank,xt,yt),
               "dense":fit_linear(xt,yt,lambda x:x),
               "flat_nn":Neighbors(xt,yt,1),"graph_knn":Neighbors(xt,yt,7),"lookup":ExactLookup(xt,yt)}
    for name,m in old_models.items():
        t=threshold(m.predict(xv),yv);result["old"].append(eval_model(name,m,old_splits,old_edges,t))
    start=time.perf_counter()
    grown,cut=bank.append(xa,xv,K1,seed+101)
    grow_ms=(time.perf_counter()-start)*1e3
    grandom,rcut=random_bank.append(xa,xv,K1,seed+201,random=True)
    zr,_=grown.encode(ds["old_test"][0]);z0,_=bank.encode(ds["old_test"][0])
    result["growth"]={"axis_ids_prefix_exact":grown.axis_ids[:len(bank.axis_ids)]==bank.axis_ids,
       "old_dictionary_bytes_exact":all(np.array_equal(a,b) for a,b in zip(bank.dictionaries,grown.dictionaries)),
       "old_test_coordinate_prefix_exact":bool(np.array_equal(zr[:,:K0],z0)),
       "new_code_old_active":float((zr[:,K0:]>0).any(1).mean()),
       "cutoff":cut,"random_cutoff":rcut,"grow_ms":grow_ms,"axis_count":len(grown.axis_ids),
       "mean_nonzero_old":float((z0>0).sum(1).mean()),"mean_nonzero_new":float((grown.encode(ds["new_composition"][0])[0]>0).sum(1).mean())}
    new_models={"sparse":axis_model(grown,xall,yall),"random":axis_model(grandom,xall,yall),
               "dense":fit_linear(xall,yall,lambda x:x),
               "flat_nn":Neighbors(xall,yall,1),"graph_knn":Neighbors(xall,yall,7),"lookup":ExactLookup(xall,yall)}
    for name,m in new_models.items():
        t=threshold(m.predict(valall),valy);result["after"].append(eval_model(name,m,after_splits,after_edges,t))
    # Revision: source row correction under fixed axes; exact stats vs replay.
    features=design(grown.encode(xall)[0]);stats=Stats.from_rows(features,yall)
    row=17;updated=yall.copy();label=int(np.flatnonzero(updated[row,:LEAVES])[0]);updated[row,label]=0.
    revised=stats.revise(features[row],yall[row],updated[row]);oracle=Stats.from_rows(features,updated)
    result["revision"]={"row":row,"corrected_label":label,"gram_exact":bool(np.array_equal(revised.gram,oracle.gram)),
        "cross_max_error":float(np.max(np.abs(revised.cross-oracle.cross))),
        "coef_max_error":float(np.max(np.abs(revised.solve()-oracle.solve()))),
        "predict_max_error":float(np.max(np.abs(design(grown.encode(ds["old_test"][0])[0])@(revised.solve()-oracle.solve())))),
        "scope":"observed label correction only; no semantic forgetting/axis unlearning"}
    # Graph structure recovery assessed against generator closure only after fit.
    expected={(i,LEAVES+j) for i,j in zip(*np.where(truth_members>0))}
    expected|={(LEAVES+i,LEAVES+PARENTS+j) for i,j in zip(*np.where(truth_pg>0))}
    expected|={(i,LEAVES+PARENTS+j) for i,j in zip(*np.where((truth_members@truth_pg)>0))}
    result["hierarchy"]={"old_edges":len(old_edges),"after_edges":len(after_edges),
        "after_true_containment_edges":len(set(after_edges)&expected),"after_extra_edges":len(set(after_edges)-expected),
        "true_edges_not_learned":len(expected-set(after_edges))}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    a=p.parse_args()
    if not set(a.seeds)<=set(SEEDS):raise ValueError("fixed seeds only")
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter()
    rows=[]
    for mode in a.modes:
        for seed in a.seeds:
            r=run(seed,mode);rows.append(r);print(mode,seed,"done",flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA1","results":rows,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
