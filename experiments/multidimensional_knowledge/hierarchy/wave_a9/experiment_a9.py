"""Measured public digits rare/open-set incremental experiment."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,hashlib,json,math,resource,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
import sklearn

SEEDS=(331,337,347)
DATA_SHA="09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22"
CAP=64*1024
BLOCK=32


def source_data():
    path=Path(sklearn.__file__).parent/"datasets/data/digits.csv.gz"
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=DATA_SHA:raise RuntimeError("bundled measured dataset changed")
    d=load_digits()
    if d.data.shape!=(1797,64)or d.target.shape!=(1797,)or not np.isfinite(d.data).all()or d.data.min()!=0 or d.data.max()!=16:
        raise RuntimeError("unexpected dataset geometry")
    return d.data.astype(np.uint8),d.target.astype(np.int16),{"sha":actual,"sklearn":sklearn.__version__,
        "numpy":np.__version__,"class_counts":np.bincount(d.target).tolist(),"duplicate_rows":len(d.data)-len(np.unique(d.data,axis=0))}


def grouped_split(x,y,seed):
    # Union contiguous source blocks that share exact raw image content.
    n=(len(x)+BLOCK-1)//BLOCK;parent=np.arange(n)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    seen={}
    for i,img in enumerate(x):
        k=img.tobytes();b=i//BLOCK
        if k in seen:parent[root(b)]=root(seen[k])
        else:seen[k]=b
    gids=np.array([root(i//BLOCK)for i in range(len(x))])
    rng=np.random.default_rng(seed)
    cls=rng.permutation(10);old=np.sort(cls[:5]);rare=np.sort(cls[5:7]);uval=int(cls[7]);utest=np.sort(cls[8:])
    group=np.unique(gids);group=np.random.default_rng(seed+1000).permutation(group)
    gt=group[:len(group)//2];gv=group[len(group)//2:3*len(group)//4];ge=group[3*len(group)//4:]
    trpool=np.flatnonzero(np.isin(gids,gt));vapool=np.flatnonzero(np.isin(gids,gv));tspool=np.flatnonzero(np.isin(gids,ge))
    oldtrain=[];raretrain=[]
    for c in old:
        rows=trpool[y[trpool]==c];oldtrain.extend(rng.permutation(rows)[:80])
    for c in rare:
        rows=trpool[y[trpool]==c]
        if len(rows)<4:raise RuntimeError("not enough actual rare train rows")
        raretrain.extend(rng.permutation(rows)[:4])
    oldtrain=np.array(oldtrain,dtype=int);raretrain=np.array(raretrain,dtype=int)
    known=np.sort(np.r_[old,rare])
    old_val=vapool[np.isin(y[vapool],old)];after_val=vapool[np.isin(y[vapool],known)];unknown_val=vapool[y[vapool]==uval]
    old_test=tspool[np.isin(y[tspool],old)];rare_test=tspool[np.isin(y[tspool],rare)];unknown_test=tspool[np.isin(y[tspool],utest)]
    receipt={"seed":seed,"old":old.tolist(),"rare":rare.tolist(),"unknown_val":uval,"unknown_test":utest.tolist(),
        "train_groups":gt.tolist(),"calibration_groups":gv.tolist(),"test_groups":ge.tolist(),
        "old_train":oldtrain.tolist(),"rare_train":raretrain.tolist(),"old_val":old_val.tolist(),
        "after_val":after_val.tolist(),"unknown_val_rows":unknown_val.tolist(),"old_test":old_test.tolist(),
        "rare_test":rare_test.tolist(),"unknown_test_rows":unknown_test.tolist()}
    return receipt


@dataclass(frozen=True)
class Scaler:
    mu:np.ndarray
    scale:np.ndarray
    @classmethod
    def from_train(cls,x):
        z=x.astype(float)/16
        return cls(z.mean(0),np.maximum(z.std(0),.1))
    def __call__(self,x):return (x.astype(float)/16-self.mu)/self.scale
    def arrays(self):return self.mu,self.scale


@dataclass(frozen=True)
class Linear:
    w:np.ndarray
    bias:np.ndarray
    classes:np.ndarray
    def score(self,z):return z@self.w.T+self.bias
    def arrays(self):return self.w,self.bias,self.classes

def logistic(z,y,balanced,seed):
    m=LogisticRegression(C=1.,solver="lbfgs",max_iter=500,class_weight="balanced"if balanced else None,random_state=seed)
    m.fit(z,y)
    return Linear(m.coef_.copy(),m.intercept_.copy(),m.classes_.copy())

def ridge(z,y):
    cls=np.unique(y);one=(y[:,None]==cls).astype(float);weight=len(y)/(len(cls)*one.sum(0)[np.searchsorted(cls,y)])
    x=np.concatenate((z,np.ones((len(z),1))),axis=1)
    g=x.T@(x*weight[:,None]);g.flat[::len(g)+1]+=.1
    w=np.linalg.solve(g,x.T@(one*weight[:,None]))
    return Linear(w[:-1].T.copy(),w[-1].copy(),cls.copy())

def conditional(z,y,shrink=True):
    cls=np.unique(y);mu=z.mean(0);means=np.stack([z[y==c].mean(0)for c in cls])
    counts=np.array([(y==c).sum()for c in cls])
    res=z-means[np.searchsorted(cls,y)]
    pooled=res.T@res/len(z);pooled.flat[::len(pooled)+1]+=.1*np.trace(pooled)/len(pooled)+.01
    effect=(means-mu)*(counts/(counts+2))[:,None] if shrink else means-mu
    w=np.linalg.solve(pooled,effect.T).T
    bias=-(w@mu)-.5*(effect*w).sum(1)
    return Linear(w,bias,cls.copy())


@dataclass(frozen=True)
class Centroid:
    means:np.ndarray
    classes:np.ndarray
    def score(self,z):return 2*z@self.means.T-(self.means*self.means).sum(1)
    def arrays(self):return self.means,self.classes

def centroid(z,y):
    classes=np.unique(y);return Centroid(np.stack([z[y==c].mean(0)for c in classes]),classes)


@dataclass(frozen=True)
class Exemplar:
    raw:np.ndarray
    labels:np.ndarray
    classes:np.ndarray
    scaler:Scaler
    def score(self,z):
        ref=self.scaler(self.raw);sim=2*z@ref.T-(ref*ref).sum(1)
        return np.stack([sim[:,self.labels==c].max(1)for c in self.classes],axis=1)
    def arrays(self):return self.raw,self.labels,self.classes


@dataclass(frozen=True)
class Configured:
    head:object
    scaler:Scaler
    cut:np.ndarray
    def arrays(self):return self.head.arrays()+self.scaler.arrays()+(self.cut,)
    def scores(self,x):return self.head.score(self.scaler(x))
    def raw(self,x):
        s=self.scores(x);order=np.argsort(-s,axis=1,kind="stable")[:,:2]
        return self.head.classes[order[:,0]],s[np.arange(len(s)),order[:,0]]-s[np.arange(len(s)),order[:,1]]
    def predict(self,x):
        label,gap=self.raw(x)
        return np.where(gap>=self.cut[0],label,-1)
    @property
    def bytes(self):return sum(a.nbytes for a in self.arrays())
    @property
    def resident(self):return sum(sys.getsizeof(a)for a in self.arrays())+sys.getsizeof(self)+sys.getsizeof(self.head)+sys.getsizeof(self.scaler)


def calibrate(head,scaler,x,y):
    s=head.score(scaler(x));order=np.argsort(-s,axis=1,kind="stable")[:,:2]
    pred=head.classes[order[:,0]];gap=s[np.arange(len(s)),order[:,0]]-s[np.arange(len(s)),order[:,1]]
    known=np.isin(y,head.classes);unk=~known
    cand=np.r_[0.,np.quantile(gap,[.05,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,1.]),np.nextafter(gap.max(),np.inf)]
    def objective(t):
        accept=gap>=t
        k=float(((pred==y)&accept&known).sum()/max(1,known.sum()))
        u=float((~accept&unk).sum()/max(1,unk.sum()))
        return ((k+u)/2,k,-t)
    return Configured(head,scaler,np.array([max(cand,key=objective)],dtype=float))


@dataclass(frozen=True)
class Hybrid:
    base:Configured
    rare:Linear
    rare_mean:np.ndarray
    rare_std:np.ndarray
    cut:np.ndarray
    def arrays(self):return self.base.arrays()+self.rare.arrays()+(self.rare_mean,self.rare_std,self.cut)
    def raw_rare(self,x):
        s=(self.rare.score(self.base.scaler(x))-self.rare_mean)/self.rare_std
        j=s.argmax(1);return self.rare.classes[j],s[np.arange(len(s)),j]
    def predict(self,x):
        pred=self.base.predict(x);label,score=self.raw_rare(x)
        return np.where((pred<0)&(score>=self.cut[0]),label,pred)
    def raw(self,x):return self.base.raw(x) # ranking audit remains dense, rescue tracked separately
    @property
    def bytes(self):return sum(a.nbytes for a in self.arrays())
    @property
    def resident(self):return sum(sys.getsizeof(a)for a in self.arrays())+sys.getsizeof(self)+sys.getsizeof(self.base)+sys.getsizeof(self.rare)


def fit_hybrid(base,proto,trainx,trainy,valx,valy,rare_classes):
    mask=np.isin(proto.classes,rare_classes)
    head=Linear(proto.w[mask].copy(),proto.bias[mask].copy(),proto.classes[mask].copy())
    raw=head.score(base.scaler(trainx))
    negatives=trainy[:,None]!=head.classes
    count=negatives.sum(0);mu=(raw*negatives).sum(0)/count
    std=np.sqrt(np.maximum(((raw-mu)**2*negatives).sum(0)/count,1e-8))
    model=Hybrid(base,head,mu,std,np.array([np.inf]))
    label,score=model.raw_rare(valx);pred=base.predict(valx);unknown=~np.isin(valy,base.head.classes)
    cand=np.r_[1.,2.,3.,4.,5.,6.,8.,np.quantile(score,[.5,.75,.9,.95,.975,.99,.995,.999])]
    eligible=[];receipts=[]
    for t in sorted(set(map(float,cand))):
        rescue=(pred<0)&(score>=t);correct=int((rescue&(label==valy)).sum());false=int((rescue&(label!=valy)).sum())
        precision=correct/max(1,correct+false);u=float((rescue&unknown).sum()/max(1,unknown.sum()))
        ok=correct>=2 and precision>=.75 and u<=.05
        r={"threshold":t,"correct":correct,"false":false,"precision":precision,"unknown_extra":u,"eligible":ok};receipts.append(r)
        if ok:eligible.append(r)
    if eligible:
        best=max(eligible,key=lambda r:(r["correct"],r["precision"],r["threshold"]))
        return Hybrid(base,head,mu,std,np.array([best["threshold"]])),{"enabled":True,"selected":best,"candidates":receipts}
    return model,{"enabled":False,"candidates":receipts}


def per_class(y,p,classes):
    rows={}
    for c in classes:
        t=y==c;q=p==c;tp=int((t&q).sum());fp=int((~t&q).sum());fn=int((t&~q).sum())
        rows[str(int(c))]={"support":int(t.sum()),"recall":tp/max(1,tp+fn),"precision":tp/max(1,tp+fp),
                          "f1":2*tp/max(1,2*tp+fp+fn)}
    return rows

def metrics(y,p,raw,classes,old,rare):
    known=np.isin(y,classes);unknown=~known;rows=per_class(y,p,classes)
    def mean(cs,k):return float(np.mean([rows[str(int(c))][k]for c in cs]))if len(cs)else None
    def raw_macro(cs):return float(np.mean([np.mean(raw[y==c]==c)for c in cs]))if len(cs)else None
    return {"known_count":int(known.sum()),"unknown_count":int(unknown.sum()),
        "known_correct_accepted":float(((p==y)&known).sum()/max(1,known.sum())),
        "known_coverage":float(((p>=0)&known).sum()/max(1,known.sum())),
        "known_accepted_accuracy":float(((p==y)&known).sum()/max(1,((p>=0)&known).sum())),
        "unknown_false_accept":float(((p>=0)&unknown).sum()/max(1,unknown.sum())),
        "known_macro_f1":mean(classes,"f1"),"old_macro_f1":mean(old,"f1"),"rare_macro_f1":mean(rare,"f1"),
        "old_macro_correct_accepted":mean(old,"recall"),"rare_macro_correct_accepted":mean(rare,"recall"),
        "old_raw_macro":raw_macro(old),"rare_raw_macro":raw_macro(rare),"per_class":rows}

def fit_all(x,y,indices,scaler,seed):
    train=x[indices];label=y[indices];z=scaler(train)
    return {"balanced_logistic":logistic(z,label,True,seed),"unweighted_logistic":logistic(z,label,False,seed),
            "balanced_ridge":ridge(z,label),"centroid":centroid(z,label),"conditional":conditional(z,label),
            "exemplar_nn":Exemplar(train.copy(),label.copy(),np.unique(label),scaler)}

def run(seed,x,y):
    split=grouped_split(x,y,seed);old=np.array(split["old"]);rare=np.array(split["rare"]);known=np.sort(np.r_[old,rare])
    ot=np.array(split["old_train"]);rt=np.array(split["rare_train"]);train=np.r_[ot,rt]
    ov=np.r_[split["old_val"],split["unknown_val_rows"]];av=np.r_[split["after_val"],split["unknown_val_rows"]]
    oldtest=np.array(split["old_test"]);raretest=np.array(split["rare_test"]);unknown=np.array(split["unknown_test_rows"])
    test=np.r_[oldtest,raretest,unknown]
    scaler=Scaler.from_train(x[ot]);t0=time.perf_counter();oldheads=fit_all(x,y,ot,scaler,seed);afterheads=fit_all(x,y,train,scaler,seed);fit_ms=(time.perf_counter()-t0)*1e3
    before={n:calibrate(h,scaler,x[ov],y[ov])for n,h in oldheads.items()}
    after={n:calibrate(h,scaler,x[av],y[av])for n,h in afterheads.items()}
    hybrid,cal=fit_hybrid(after["balanced_logistic"],afterheads["conditional"],x[train],y[train],x[av],y[av],rare)
    after["hybrid"]=hybrid;before["hybrid"]=before["balanced_logistic"]
    out=[]
    for n,m in after.items():
        b=before[n];p0=b.predict(x[oldtest]);r0,_=b.raw(x[oldtest])
        ttimes=[];m.predict(x[test])
        for _ in range(3):t0=time.perf_counter();p=m.predict(x[test]);ttimes.append(time.perf_counter()-t0)
        raw,_=m.raw(x[test]);row={"name":n,"numeric_payload_bytes":m.bytes,"resident_estimate":m.resident,
             "median_predict_ms":float(np.median(ttimes))*1e3,
             "before_old":metrics(y[oldtest],p0,r0,old,old,np.array([],dtype=int)),
             "after":metrics(y[test],p,raw,known,old,rare),
             "old_correct_retained":int(((p0==y[oldtest])&(p[:len(oldtest)]==y[oldtest])).sum()),
             "old_correct_before":int((p0==y[oldtest]).sum()),
             "test_predictions":p.tolist(),"test_raw_top1":raw.tolist()}
        if m.bytes>CAP or m.resident>CAP:raise AssertionError(("inference cap",n,m.bytes,m.resident))
        if n=="hybrid":
            base=after["balanced_logistic"].predict(x[test]);changed=p!=base
            if np.any(changed&(base>=0)):raise AssertionError("hybrid changed accepted dense decision")
            row["hybrid"]={"accepted_base_preserved":True,"rescued_correct":int((changed&(p==y[test])).sum()),
                          "rescued_wrong":int((changed&(p!=y[test])).sum()),
                          "rescued_unknown":int((changed&~np.isin(y[test],known)).sum())}
        out.append(row)
    if any((y[rt]==c).sum()!=4 for c in rare):raise AssertionError("rare source count")
    return {"seed":seed,"split":split,"old_train_count":len(ot),"rare_train_count":len(rt),"known_val_count":len(av)-len(split["unknown_val_rows"]),"unknown_val_count":len(split["unknown_val_rows"]),"test_count":len(test),
            "fit_all_heads_ms":fit_ms,"overlay":cal,"models":out}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();x,y,source=source_data();r=[]
    for seed in SEEDS:r.append(run(seed,x,y));print(seed,"done",flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA9-digits","source":source,"rows":r,"wall_s":time.perf_counter()-start,
        "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2,allow_nan=False))
if __name__=="__main__":main()
